// SPDX-License-Identifier: MIT
#include "qwen4_adapter.hpp"
#include "strata/artifact/fitq_probe.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/fitq_provider_policy.hpp"
#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/additive_cvec.hpp"
#ifdef TUNDRA_QWEN4_REGISTRY
TUNDRA_REGISTER_ADAPTER(qwen4, tundra::adapters::Qwen4Adapter)
TUNDRA_ADAPTER_ANCHOR(qwen4)
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace tundra::adapters {
namespace {
namespace fs = std::filesystem;
using Kind = core::SpecDecKind;
using Tier = core::OffloadTier;

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return out;
}

bool supported(std::string_view arch) {
    return arch == "qwen4exp" || arch == "qwen4_exp" || arch == "qwen4_moe" || arch == "qwen4moe" ||
           arch == "qwen4exp_q4_lite" || arch == "q4_lite" || arch == "flash_next";
}

std::string pack_source(const fs::path& path) {
    std::ifstream index(path / "index.txt");
    std::string first;
    std::getline(index, first);
    if (!first.starts_with("# strata pack index")) return {};
    auto at = first.rfind(" from ");
    if (at == first.npos) return {};
    std::string name = first.substr(at + 6);
    if (!name.empty() && name.back() == '\r') name.pop_back();
    if (name.find_first_of("/\\") != name.npos || !name.ends_with(".gguf")) return {};
    return name;
}

// Pair by the source recorded by the packer, not by a quant substring.
// Different quantizations (and even different trunks) can share a directory.
fs::path find_pack(const fs::path& model) {
    const auto dir = fs::absolute(model).parent_path();
    for (const auto& root : {dir, dir / "packs", dir.parent_path() / "packs"}) {
        std::error_code ec;
        std::vector<fs::path> matches;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const auto& p = it->path();
            if (root == dir && !p.filename().string().starts_with("pack-")) continue;
            std::error_code ignored;
            if (fs::is_regular_file(p / "index.txt", ignored) && pack_source(p) == model.filename())
                matches.push_back(p);
        }
        if (!matches.empty()) return *std::min_element(matches.begin(), matches.end());
    }
    return {};
}

fs::path pack_model(const fs::path& pack) {
    const auto name = pack_source(pack);
    if (name.empty()) return {};
    const auto dir = fs::absolute(pack).parent_path();
    for (const auto& root : {pack, dir, dir.parent_path()})
        if (fs::is_regular_file(root / name)) return root / name;
    if (dir.filename() == "packs") {
        std::error_code ec;
        for (fs::directory_iterator it(dir.parent_path(), ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code ignored;
            if (fs::is_regular_file(it->path() / name, ignored)) return it->path() / name;
        }
    }
    return {};
}

std::string model_name(const fs::path& path) {
    if (fs::is_directory(path))
        if (auto name = pack_source(path); !name.empty()) return lower(name);
    return lower(path.filename().string());
}

bool flash(std::string_view name) {
    return name.find("qwen3.8-flash-next") != name.npos || name.find("flash_next") != name.npos;
}

Qwen4Shape shape_of(const fs::path& path) {
    if (lower(path.extension().string()) == ".gguf" && fs::is_regular_file(path)) {
        strata::GgufFile file(path.string());
        auto arch = file.get("general.architecture");
        if (!arch || !supported(arch->s)) throw std::invalid_argument("not a Qwen4 GGUF");
        if (auto width = file.get(arch->s + ".embedding_length")) {
            if (width->u == 2048) return Qwen4Shape::Lite;
            if (width->u == 2560) return Qwen4Shape::FlashNext;
            throw std::invalid_argument("unsupported Qwen4 embedding width");
        }
        if (arch->s == "flash_next") return Qwen4Shape::FlashNext;
    }
    return flash(model_name(path)) ? Qwen4Shape::FlashNext : Qwen4Shape::Lite;
}

// Resolve only known sidecars in this model tree. Do not scan unrelated
// downloads or rely on the name of the CLI family that happened to start us.
std::string sidecar(const fs::path& path, std::initializer_list<const char*> names) {
    auto dir = fs::is_directory(path) ? path : path.parent_path();
    if (dir.empty()) dir = ".";
    for (int n = 0; n < 3 && !dir.empty() && dir != dir.root_path(); ++n, dir = dir.parent_path()) {
        for (auto name : names) {
            std::error_code error;
            if (fs::is_regular_file(dir / name, error)) return (dir / name).string();
        }
    }
    return {};
}

bool matches_pack(const std::string& path, int width) {
    std::ifstream in(path, std::ios::binary);
    std::array<uint32_t,3> h{};
    if (!in.read(reinterpret_cast<char*>(h.data()), 12) || std::memcmp(h.data(), "DF2P", 4) ||
        h[1] != 1 || !h[2] || h[2] > (1u << 20)) return false;
    std::string index(h[2], '\0');
    return in.read(index.data(), h[2]) &&
           ("\n" + index).find("\ncfg hidden " + std::to_string(width) + "\n") != index.npos;
}
} // namespace

core::ModelCapabilities Qwen4Adapter::capabilities() const noexcept {
    core::ModelCapabilities caps{"qwen4"};
    caps.supports_vision = true;
    // The core router resolves Auto before opening the session. Keep it
    // conditional until we know the actual GGUF and its adjacent sidecars.
    caps.native_specdec = Kind::Auto;
    return caps;
}

bool Qwen4Adapter::probe_gguf(std::string_view arch, std::string_view path) const {
    if (!arch.empty()) return supported(lower(arch));
    if (path.empty()) return false;
    try {
        fs::path file(path);
        if (lower(file.extension().string()) == ".gguf" && fs::is_regular_file(file)) {
            strata::GgufFile gguf(file.string());
            auto a = gguf.get("general.architecture");
            return a && supported(a->s);
        }
        auto name = model_name(file);
        return flash(name) || name.find("qwen4-35b-a3b") != name.npos ||
               name.find("q4_lite") != name.npos || name.find("qwen4_moe") != name.npos;
    } catch (const std::exception&) {
        return false;
    }
}

Qwen4Shape shape_of_fitq(const fs::path& path) {
    strata::artifact::fitq::FitqProbeResult probe;
    if (!strata::artifact::fitq::probe_fitq_path(path.string(), probe) || !probe.is_fitq) {
        throw std::invalid_argument("Qwen4: --fitq path is not a valid FITQ 2.0 checkpoint");
    }
    const std::string arch = lower(probe.model_type);
    if (!arch.empty() && !supported(arch)) {
        throw std::invalid_argument("Qwen4: unsupported FITQ model_type '" + probe.model_type + "'");
    }
    if (arch == "flash_next" || flash(model_name(path))) return Qwen4Shape::FlashNext;
    return Qwen4Shape::Lite;
}

bool validate_fitq_native_args(std::string_view fitq_path,
                               const std::vector<std::string>& words,
                               bool has_loras,
                               std::string& err) {
    auto flag_val = [&](std::string_view key, bool& present) -> std::string_view {
        present = false;
        for (std::size_t i = 0; i < words.size(); ++i) {
            if (words[i] == "--") break;
            if (words[i] == key) {
                present = true;
                return (i + 1 < words.size()) ? std::string_view(words[i + 1]) : std::string_view{};
            }
            const auto eq = words[i].find('=');
            if (eq != std::string::npos && std::string_view(words[i]).substr(0, eq) == key) {
                present = true;
                return std::string_view(words[i]).substr(eq + 1);
            }
        }
        return {};
    };
    auto has_flag = [&](std::string_view key) {
        bool present = false;
        (void) flag_val(key, present);
        return present;
    };

    strata::core::FitqCliState fcs;
    fcs.fitq_path = fitq_path;
    fcs.pack_given = has_flag("--pack");
    fcs.native_given = has_flag("--native") || has_flag("--native-dense-gguf") ||
                       has_flag("--native-head-gguf") || has_flag("--model");
    fcs.ple_gguf_given = has_flag("--ple-gguf");
    fcs.embd_gguf_given = has_flag("--embd-gguf");
    fcs.expert_profile_given = has_flag("--expert-profile") || has_flag("--expert-profile-save");
    fcs.mmap_experts_given = has_flag("--mmap-experts");
    fcs.lora_given = has_loras || has_flag("--lora");

    bool ple_io_seen = false;
    const auto ple_io_v = flag_val("--ple-io", ple_io_seen);
    if (ple_io_seen) {
        fcs.ple_io_explicit = true;
        fcs.ple_io = ple_io_v;
    }
    bool ec_seen = false;
    const auto ec_v = flag_val("--expert-cache", ec_seen);
    if (ec_seen) {
        fcs.expert_cache_given = true;
        fcs.expert_cache = (ec_v == "0") ? 0 : -1;
    }
    bool ae_seen = false;
    const auto ae_v = flag_val("--adapt-every", ae_seen);
    if (ae_seen) {
        fcs.adapt_every_given = true;
        fcs.adapt_every = (ae_v == "0") ? 0 : 1;
    }
    bool sp_seen = false;
    const auto sp_v = flag_val("--spec", sp_seen);
    if (sp_seen) {
        fcs.spec_given = true;
        fcs.spec = std::atoi(std::string(sp_v).c_str());
    }
    bool pf_seen = false;
    const auto pf_v = flag_val("--prefill", pf_seen);
    if (pf_seen) {
        fcs.prefill_given = true;
        if (pf_v == "auto" || pf_v.starts_with("auto:")) {
            fcs.prefill_chunk = 8192;
        } else {
            fcs.prefill_chunk = std::atoll(std::string(pf_v).c_str());
        }
    }
    return strata::core::apply_fitq_cli_policy(fcs, err);
}

Qwen4Plan qwen4_plan(const core::ExecutionConfig& input) {
    const bool fitq_opt_in = !input.fitq_path.empty();
    if (fitq_opt_in) {
        if (!input.model_path.empty())
            throw std::invalid_argument("Qwen4: conflicting weight sources (--fitq cannot be combined with model_path)");
        if (!input.expert_profile_path.empty())
            throw std::invalid_argument("Qwen4: --fitq cannot be combined with --expert-profile");
        if (!input.lora_adapters.empty())
            throw std::invalid_argument("Qwen4: --fitq does not support --lora");
        if (!input.looped_adapter_path.empty())
            throw std::invalid_argument("Qwen4: --fitq does not support --looped-adapter");
        if (input.vram_hot_slots > 0)
            throw std::invalid_argument("Qwen4: --fitq keeps routed experts in compressed FITQ VRAM storage (--expert-cache must be 0)");
        if (input.offload_tier == Tier::RAM)
            throw std::invalid_argument("Qwen4: --fitq does not support --offload ram (--ple-io ram); use vram or nvme");
    } else if (input.model_path.empty()) {
        throw std::invalid_argument("Qwen4 needs a model path");
    }
    const fs::path model(fitq_opt_in ? input.fitq_path : input.model_path);
    Qwen4Plan p{fitq_opt_in ? shape_of_fitq(model) : shape_of(model), input, {}, {}};
    auto& c = p.config;
    const auto order = model.extension() == ".strata" ? GdnOrder::Grouped : GdnOrder::Tiled;
    const int tp = c.tp_degree, ep = c.ep_degree;
    if (tp < 1 || ep < 1) throw std::invalid_argument("Qwen4: invalid degree");
    for (int e = 0; e < ep; ++e) for (int t = 0; t < tp; ++t)
        p.shards.push_back(qwen4_tp_shard_plan(p.shape, tp, ep, t, e, order));
    const bool lite = p.shape == Qwen4Shape::Lite;
    if (c.defaults.vision && c.vision_path.empty())
        c.vision_path = sidecar(model, {"vision/mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"});
    if (c.specdec_kind == Kind::Auto || c.specdec_kind == Kind::DFlash2) {
        if (c.drafter_path.empty()) {
            auto pack = lite ? sidecar(model, {"DFlash2/dflash2-q4_0-sel4.pack", "DFlash2/dflash2-q4_0.pack",
                                               "DFlash2/dflash2-q8-sel4.pack", "DFlash2/dflash2-q8.pack"})
                             : sidecar(model, {"dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack",
                                               "dflash2/qwen3.8-flash-next-dflash2.q4_0.pack"});
            if (!pack.empty() && matches_pack(pack, p.shards.front().hidden)) c.drafter_path = pack;
        }
        if (!c.drafter_path.empty()) {
            c.specdec_kind = Kind::DFlash2;
            p.draft_vocab = sidecar(c.drafter_path, {"draft_vocab.bin", "MTP/rt-q4_0-dvocab/draft_vocab.bin",
                                                      "MTP/rt-q5k-dvocab/draft_vocab.bin", "mtp/rt/draft_vocab.bin"});
        } else if (c.specdec_kind == Kind::DFlash2) {
            throw std::invalid_argument("Qwen4: DFlash2 needs a matching drafter");
        } else {
            c.specdec_kind = sidecar(model, {"MTP/rt-q4_0/dense.bin", "mtp/rt/dense.bin"}).empty()
                ? Kind::Off : Kind::MTP;
        }
    }
    if (c.specdec_kind != Kind::DFlash2 && c.specdec_kind != Kind::MTP && c.specdec_kind != Kind::Off)
        throw std::invalid_argument("Qwen4 supports only DFlash2, MTP and off");
    for (const auto& v : c.control_vectors)
        if (v.path.empty() || !std::isfinite(v.scale) || v.layer_begin < 0 ||
            v.layer_begin >= p.shards.front().layers || v.layer_end >= p.shards.front().layers ||
            (v.layer_end != -1 && v.layer_end < v.layer_begin))
            throw std::invalid_argument("invalid Qwen4 control vector");
    for (const auto& l : c.lora_adapters)
        if (l.path.empty() || !std::isfinite(l.scale))
            throw std::invalid_argument("invalid Qwen4 LoRA adapter");
    return p;
}

std::vector<std::string> qwen4_native_args(const Qwen4Plan& p, std::vector<std::string> a) {
    const auto& c = p.config;
    const bool fitq_opt_in = !c.fitq_path.empty();
    if (fitq_opt_in) {
        std::string ferr;
        if (!validate_fitq_native_args(c.fitq_path, a, !c.lora_adapters.empty(), ferr)) {
            throw std::invalid_argument("Qwen4: " + ferr);
        }
    }
    auto has = [&](std::string_view key) { return std::find(a.begin(), a.end(), key) != a.end(); };
    auto put = [&](std::string key, std::string value) {
        if (!value.empty() && !has(key)) { a.push_back(std::move(key)); a.push_back(std::move(value)); }
    };
    const fs::path model(fitq_opt_in ? c.fitq_path : c.model_path);
    if (fitq_opt_in) {
        put("--fitq", c.fitq_path);
    } else {
        if (fs::is_directory(model)) {
            put("--pack", c.model_path);
            if (!has("--native")) put("--native", pack_model(model).string());
        } else put("--native", c.model_path);
        if (!has("--pack") && model.extension() == ".gguf") put("--pack", find_pack(model).string());
        put("--prefill", "auto");
    }
    [&]<class Config>(const Config& config) {
        if constexpr (requires { config.max_context; })
            if (config.max_context > 0) put("--max-context", std::to_string(config.max_context));
    }(c);
    if (has("--serve")) {
        if (!c.defaults.vision) std::erase(a, "--vision");
        if (!c.defaults.prompt_cache) {
            for (auto i = a.begin(); i != a.end(); ++i)
                if (*i == "--prompt-cache" && i + 1 != a.end()) *(i + 1) = "0";
        }
        if (c.defaults.vision && !has("--vision")) a.emplace_back("--vision");
        put("--prompt-cache", c.defaults.prompt_cache ? "6" : "0");
    }
    if (!c.device_ids.empty()) put("--gpu", std::to_string(c.device_ids.front()));
    if (!fitq_opt_in) {
        if (!has("--expert-profile")) {
            auto profile = c.expert_profile_path;
            if (profile.empty() && !has("--expert-profile-save")) profile = p.shape == Qwen4Shape::Lite
                ? sidecar(model, {"expert-profile-40x256.bin"})
                : sidecar(model, {"expert-profile-48x512.bin"});
            put("--expert-profile", profile);
        }
        put("--loop-adapter", c.looped_adapter_path);
        if (c.cpu_lane_threads > 0) put("--pool-workers", std::to_string(c.cpu_lane_threads));
        put("--expert-cache", c.vram_hot_slots ? std::to_string(c.vram_hot_slots) : "auto");
        if (c.offload_tier == Tier::RAM) put("--ple-io", "ram");
        if (c.offload_tier == Tier::NVMe) {
            put("--ple-io", c.nvme_direct_io ? "direct" : "mmap");
            if (!has("--mmap-experts")) a.emplace_back("--mmap-experts");
        }
    } else if (c.offload_tier == Tier::NVMe) {
        put("--ple-io", c.nvme_direct_io ? "direct" : "mmap");
    }
    if (!has("--draft") && !has("--mtp")) {
        if (c.specdec_kind == Kind::DFlash2) {
            put("--draft", "dflash2");
            put("--draft-model", c.drafter_path);
            if (p.shape == Qwen4Shape::Lite) put("--draft-tap", "block-input");
            put("--mtp-draft-vocab", p.draft_vocab);
        } else if (c.specdec_kind == Kind::MTP) {
            auto dense = sidecar(model, {"MTP/rt-q4_0/dense.bin", "mtp/rt/dense.bin"});
            put("--mtp", c.drafter_path.empty() ? fs::path(dense).parent_path().string() : c.drafter_path);
            if (!has("--mtp")) throw std::invalid_argument("Qwen4: MTP needs a runtime pack");
            put("--draft", "mtp");
        } else {
            put("--lookup-max-t", "0");
            put("--suffix-draft", "0");
        }
    }
    // The native pack verifier needs a window even without a draft source.
    put("--spec", std::to_string(c.specdec_kind == Kind::Off ? 2 :
          c.specdec_max_draft > 0 ? std::max(2, c.specdec_max_draft) : c.specdec_kind == Kind::MTP ? 2 : 8));
    if (!c.control_vectors.empty()) {
        const auto& first = c.control_vectors.front();
        bool is_additive = false;
        if (c.control_vectors.size() == 1) {
            std::string arch, perr;
            is_additive = (core::peek_cvec_gguf_kind(first.path, arch, perr) == core::CvecGgufKind::Additive);
        }
        if (c.control_vectors.size() == 1 && (is_additive || (!first.scale_explicit && first.scale == 1.0f))) {
            if (first.path.find(',') != std::string::npos)
                throw std::invalid_argument("use the in-process ControlBank for independent vector ranges");
            put("--cvec", first.path);
            if (first.scale_explicit) {
                std::ostringstream sc;
                sc.imbue(std::locale::classic());
                sc << std::setprecision(9) << first.scale;
                put("--cvec-scale", sc.str());
            }
        } else {
            std::ostringstream specs;
            specs.imbue(std::locale::classic());
            for (const auto& v : c.control_vectors) {
                if (v.layer_begin != first.layer_begin || v.layer_end != first.layer_end ||
                    v.path.find(',') != std::string::npos)
                    throw std::invalid_argument("use the in-process ControlBank for independent vector ranges");
                if (&v != &first) specs << ',';
                specs << v.path << ':' << std::setprecision(9) << v.scale;
            }
            put("--control-vector-scaled", specs.str());
        }
        if (!has("--control-vector-layer-range") && (first.layer_begin > 0 || first.layer_end >= 0))
            a.insert(a.end(), {"--control-vector-layer-range", std::to_string(first.layer_begin),
                std::to_string(first.layer_end < 0 ? p.shards.front().layers - 1 : first.layer_end)});
        if (c.cvec_start_explicit || c.cvec_start != 1024)
            put("--cvec-start", std::to_string(c.cvec_start));
        if (c.cvec_gate_explicit || (!c.cvec_gate.empty() && c.cvec_gate != "think"))
            put("--cvec-gate", c.cvec_gate);
        if (c.cvec_deadline_explicit || c.cvec_deadline != 0)
            put("--cvec-deadline", std::to_string(c.cvec_deadline));
    }
    for (const auto& l : c.lora_adapters) {
        a.emplace_back("--lora");
        if (l.scale_explicit || l.scale != 1.0f) {
            std::ostringstream sc;
            sc.imbue(std::locale::classic());
            sc << l.path << ':' << std::setprecision(9) << l.scale;
            a.push_back(sc.str());
        } else {
            a.push_back(l.path);
        }
    }
    return a;
}

bool qwen4_translate_entry_args(std::span<const std::string_view> raw_args,
                                const core::EnvLookup& env,
                                std::vector<std::string>& out_args,
                                std::vector<std::string>& errors) {
    out_args.clear();
    errors.clear();

    std::vector<std::string> words;
    std::vector<std::string> lora_tokens;
    bool after_double_dash = false;
    for (std::size_t i = 0; i < raw_args.size(); ++i) {
        const std::string_view word = raw_args[i];
        if (after_double_dash) {
            words.emplace_back(word);
            continue;
        }
        if (word == "--") {
            after_double_dash = true;
            words.emplace_back(word);
            continue;
        }
        if (word == "--lora") {
            lora_tokens.emplace_back(word);
            if (i + 1 < raw_args.size() && raw_args[i + 1].substr(0, 2) != "--") {
                lora_tokens.emplace_back(raw_args[++i]);
            }
            continue;
        }
        if (word.starts_with("--lora=")) {
            lora_tokens.emplace_back(word);
            continue;
        }
        const auto eq = word.find('=');
        const auto key = word.substr(0, eq);
        if (eq != word.npos && (key == "--native" || key == "--pack" || key == "--fitq" || key == "--max-context" ||
                                key == "--context" || key == "--draft-model" || key == "--expert-profile" ||
                                key == "--kv" || key == "--kv-type")) {
            words.emplace_back(key);
            words.emplace_back(word.substr(eq + 1));
        } else {
            words.emplace_back(word);
        }
    }

    const core::EnvLookup lora_only_env = [&](std::string_view name) -> std::optional<std::string> {
        if (!env) return std::nullopt;
        if (name == "TUNDRA_LORA" || name == "STRATA_LORA") return env(name);
        return std::nullopt;
    };
    const core::EnvLookup non_lora_env = [&](std::string_view name) -> std::optional<std::string> {
        if (!env) return std::nullopt;
        if (name == "TUNDRA_LORA" || name == "STRATA_LORA") return std::nullopt;
        return env(name);
    };

    std::vector<std::string_view> lora_views(lora_tokens.begin(), lora_tokens.end());
    auto lora_parsed = core::parse_cli(lora_views, lora_only_env);
    if (!lora_parsed.ok()) {
        errors = std::move(lora_parsed.errors);
        return false;
    }
    const auto& loras = lora_parsed.config.lora_adapters;

    auto value = [&](std::string_view key) -> std::string_view {
        for (std::size_t i = 0; i < words.size(); ++i) {
            if (words[i] == "--") break;
            if (words[i] == key) return (i + 1 < words.size()) ? std::string_view(words[i + 1]) : std::string_view{};
        }
        return {};
    };
    auto has = [&](std::string_view key) {
        for (const auto& w : words) {
            if (w == "--") break;
            if (std::string_view(w).substr(0, w.find('=')) == key) return true;
        }
        return false;
    };
    auto requested = [&](std::string_view flag, const char* suffix) {
        if (has(flag)) return true;
        if (non_lora_env) {
            for (const char* prefix : {"TUNDRA_", "STRATA_"}) {
                if (auto v = non_lora_env(std::string(prefix) + suffix); v && !v->empty()) {
                    const auto first = v->find_first_not_of(" \t\r\n");
                    if (first != std::string::npos) return true;
                }
            }
        }
        return false;
    };

    const auto is_hy41_arch = [](std::string_view a) noexcept {
        return a == "hy_v4_flash" || a == "hy41" || a == "hy_v4_1_flash" ||
               a == "hy4flash" || a == "hy4-flash";
    };
    const auto model = value("--native"), pack = value("--pack"), fitq = value("--fitq"), draft = value("--draft-model");
    if (!fitq.empty()) {
        std::string ferr;
        if (!validate_fitq_native_args(fitq, words, !loras.empty(), ferr)) {
            errors.emplace_back(std::move(ferr));
            return false;
        }
    }
    if (!loras.empty()) {
        if (has("--hy41-direct")) {
            if (!pack.empty()) {
                errors.emplace_back("--lora: Hy4.1 legacy --pack mode does not support --lora; use direct GGUF");
                return false;
            }
            if (!model.empty()) {
                auto arch = core::read_gguf_architecture(model);
                if (!arch || arch->empty() || !is_hy41_arch(*arch)) {
                    errors.emplace_back("--lora: --hy41-direct requires a Hy4.1-Flash GGUF model, got '" +
                                        (arch && !arch->empty() ? *arch : std::string("<unknown>")) + "'");
                    return false;
                }
            }
        } else if (!model.empty()) {
            auto arch = core::read_gguf_architecture(model);
            if (arch && is_hy41_arch(*arch)) {
                if (!pack.empty()) {
                    errors.emplace_back("--lora: Hy4.1 legacy --pack mode does not support --lora; use direct GGUF");
                    return false;
                }
            } else if (!arch || arch->empty() || !Qwen4Adapter{}.probe_gguf(*arch, model)) {
                errors.emplace_back("--lora: unsupported model architecture '" +
                                    (arch && !arch->empty() ? *arch : std::string("<unknown>")) +
                                    "' (supported GGUF families: Qwen4, Flash-Next, Muse-Glimmer, Hy4.1-Flash direct)");
                return false;
            }
        } else if (!pack.empty() && !Qwen4Adapter{}.probe_gguf("", pack)) {
            errors.emplace_back("--lora: unsupported model pack (supported GGUF families: Qwen4, Flash-Next, Muse-Glimmer, Hy4.1-Flash direct)");
            return false;
        }
    }

    auto append_loras = [&](std::vector<std::string>& dst) {
        for (const auto& l : loras) {
            dst.emplace_back("--lora");
            if (l.scale_explicit || l.scale != 1.0f) {
                std::ostringstream sc;
                sc.imbue(std::locale::classic());
                sc << l.path << ':' << std::setprecision(9) << l.scale;
                dst.push_back(sc.str());
            } else {
                dst.push_back(l.path);
            }
        }
    };

    if ((model.empty() && pack.empty() && fitq.empty()) || has("--hy41-direct")) {
        out_args = std::move(words);
        append_loras(out_args);
        return true;
    }

    const bool spec = requested("--specdec", "SPECDEC");
    const bool offload = requested("--offload", "OFFLOAD");
    const bool modular = spec || offload || requested("--parallel", "PARALLEL") ||
        requested("--tp", "TP") || requested("--ep", "EP") || requested("--cvec", "CVEC") ||
        requested("--expert-predictor", "EXPERT_PREDICTOR") || requested("--router-plugin", "ROUTER_PLUGIN") ||
        requested("--looped-adapter", "LOOPED_ADAPTER") || requested("--no-vision", "DISABLE") ||
        has("--no-tools") || has("--no-thinking") || has("--no-prompt-cache") ||
        has("--cvec-scale") || has("--cvec-layers") || has("--cvec-start") ||
        has("--cvec-gate") || has("--cvec-deadline") || has("--context") ||
        (!has("--max-context") && requested("--max-context", "MAX_CONTEXT"));
    if (!modular && (!has("--serve") || has("--draft") || has("--mtp") || has("--spec"))) {
        out_args = std::move(words);
        append_loras(out_args);
        return true;
    }

    try {
        if (!model.empty()) {
            auto arch = core::read_gguf_architecture(model);
            if (arch && !Qwen4Adapter{}.probe_gguf(*arch, model)) {
                out_args = std::move(words);
                append_loras(out_args);
                return true;
            }
        }
        std::vector<std::string_view> views(words.begin(), words.end());
        auto parsed = core::parse_cli(views, non_lora_env);
        if (!parsed.ok()) {
            errors = std::move(parsed.errors);
            return false;
        }
        auto& c = parsed.config;
        if (!fitq.empty()) {
            c.fitq_path = std::string(fitq);
            c.model_path.clear();
        } else {
            c.model_path = model.empty() ? pack : model;
        }
        if (!draft.empty()) c.drafter_path = draft;
        if (c.tp_degree > 1 || c.ep_degree > 1)
            throw std::invalid_argument("only --tp 1 and --ep 1 are supported by the native runner");
        if (!c.expert_predictor_path.empty() || !c.router_plugin_spec.empty())
            throw std::invalid_argument("--expert-predictor and --router-plugin need an in-process modular host");
        auto& a = parsed.passthrough;
        std::replace(a.begin(), a.end(), std::string("--context"), std::string("--max-context"));
        auto drop = [&](std::string_view key) {
            for (auto it = a.begin(); it != a.end();)
                if (*it == key) it = a.erase(it, it + (std::min)(std::ptrdiff_t{2}, a.end() - it));
                else ++it;
        };
        if (offload) {
            drop("--ple-io");
            std::erase(a, "--mmap-experts");
        }
        if (spec && c.specdec_kind != core::SpecDecKind::Auto) {
            drop("--draft");
            if (c.specdec_kind != core::SpecDecKind::MTP) drop("--mtp");
            if (c.specdec_kind != core::SpecDecKind::DFlash2) {
                drop("--draft-model");
                drop("--draft-tap");
                c.drafter_path.clear();
            }
            if (c.specdec_kind == core::SpecDecKind::Off) {
                drop("--lookup-max-t");
                drop("--suffix-draft");
            }
        }
        auto plan = qwen4_plan(c);
        out_args = qwen4_native_args(plan, std::move(a));
        append_loras(out_args);
        return true;
    } catch (const std::exception& error) {
        errors.emplace_back(error.what());
        return false;
    }
}

} // namespace tundra::adapters
