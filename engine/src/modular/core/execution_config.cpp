// Names, checks and the capability rule of tundra::core::ExecutionConfig.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>

#include "tundra/core/capabilities.hpp"
#include "tundra/core/cli_parser.hpp"
#include "text.hpp"

namespace tundra::core {
namespace fs = std::filesystem;
using detail::iends_with;
using detail::iequals;
using detail::lower;

namespace {

fs::path to_path(std::string_view text) { return fs::path(std::string(text)); }

bool file_exists(const fs::path& path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec) && !ec;
}

// Two names of one file: the same file on disk, or the same absolute path when
// one of them is not there yet.
bool same_file(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (fs::exists(a, ec) && fs::exists(b, ec)) {
        const bool same = fs::equivalent(a, b, ec);
        if (!ec) return same;
    }
    std::error_code ea, eb;
    const fs::path abs_a = fs::weakly_canonical(fs::absolute(a, ea), ea);
    const fs::path abs_b = fs::weakly_canonical(fs::absolute(b, eb), eb);
    if (ea || eb) return a.lexically_normal() == b.lexically_normal();
    return abs_a == abs_b;
}

// name or name:arg, the name made of letters, digits, '_', '-' and '.'.
bool valid_router_plugin(std::string_view spec) {
    const std::size_t colon = spec.find(':');
    const std::string_view name = spec.substr(0, colon);
    if (name.empty()) return false;
    const auto word = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    if (!word(name.front())) return false;
    for (char c : name)
        if (!word(c) && c != '-' && c != '.') return false;
    return colon == std::string_view::npos || colon + 1 < spec.size();
}

void check_gguf(std::vector<std::string>& errors, std::string_view flag, const std::string& path, bool check_files) {
    if (path.empty()) return;
    if (!iends_with(path, ".gguf")) {
        errors.push_back(std::string(flag) + ": a .gguf file is expected, got '" + path + "'");
        return;
    }
    if (check_files && !file_exists(to_path(path)))
        errors.push_back(std::string(flag) + ": file not found: " + path);
}

} // namespace

std::string_view to_string(ParallelMode mode) noexcept {
    switch (mode) {
        case ParallelMode::Single: return "single";
        case ParallelMode::TP: return "tp";
        case ParallelMode::EP: return "ep";
        case ParallelMode::Hybrid: return "hybrid";
    }
    return "?";
}

std::string_view to_string(OffloadTier tier) noexcept {
    switch (tier) {
        case OffloadTier::VRAM: return "vram";
        case OffloadTier::RAM: return "ram";
        case OffloadTier::NVMe: return "nvme";
    }
    return "?";
}

std::string_view to_string(SpecDecKind kind) noexcept {
    switch (kind) {
        case SpecDecKind::Auto: return "auto";
        case SpecDecKind::Off: return "off";
        case SpecDecKind::DFlash2: return "dflash2";
        case SpecDecKind::DFly: return "dfly";
        case SpecDecKind::DSpark: return "dspark";
        case SpecDecKind::MTP: return "mtp";
    }
    return "?";
}

std::optional<ParallelMode> parse_parallel_mode(std::string_view text) noexcept {
    if (iequals(text, "tp")) return ParallelMode::TP;
    if (iequals(text, "ep")) return ParallelMode::EP;
    if (iequals(text, "hybrid")) return ParallelMode::Hybrid;
    return std::nullopt;
}

std::optional<OffloadTier> parse_offload_tier(std::string_view text) noexcept {
    if (iequals(text, "vram")) return OffloadTier::VRAM;
    if (iequals(text, "ram")) return OffloadTier::RAM;
    if (iequals(text, "nvme")) return OffloadTier::NVMe;
    return std::nullopt;
}

std::optional<SpecDecKind> parse_specdec_kind(std::string_view text) noexcept {
    if (iequals(text, "auto")) return SpecDecKind::Auto;
    if (iequals(text, "off")) return SpecDecKind::Off;
    if (iequals(text, "dflash2")) return SpecDecKind::DFlash2;
    if (iequals(text, "dfly")) return SpecDecKind::DFly;
    if (iequals(text, "dspark")) return SpecDecKind::DSpark;
    if (iequals(text, "mtp")) return SpecDecKind::MTP;
    return std::nullopt;
}

bool is_known_family(std::string_view family_id) noexcept {
    return std::find(kFamilyIds.begin(), kFamilyIds.end(), family_id) != kFamilyIds.end();
}

bool is_expert_profile(const ExecutionConfig& config, std::string_view path) {
    if (config.expert_profile_path.empty() || path.empty()) return false;
    return same_file(to_path(config.expert_profile_path), to_path(path));
}

std::vector<std::string> validate(const ExecutionConfig& config, bool check_files,
                                  std::string_view expert_profile_save_path) {
    std::vector<std::string> errors;
    const int tp = config.tp_degree, ep = config.ep_degree;
    const bool tp_ok = is_valid_parallel_degree(tp), ep_ok = is_valid_parallel_degree(ep);
    if (!tp_ok) errors.push_back("--tp must be 1, 2 or 4, got " + std::to_string(tp));
    if (!ep_ok) errors.push_back("--ep must be 1, 2 or 4, got " + std::to_string(ep));

    if (static_cast<unsigned>(config.parallel_mode) > static_cast<unsigned>(ParallelMode::Hybrid))
        errors.push_back("the parallel mode is not one of single, tp, ep, hybrid");
    else if (tp_ok && ep_ok) {
        switch (config.parallel_mode) {
            case ParallelMode::Single:
                if (tp > 1 || ep > 1)
                    errors.push_back("the parallel mode is single, but --tp " + std::to_string(tp) + " --ep " +
                                     std::to_string(ep) + " ask for more than one GPU");
                break;
            case ParallelMode::TP:
                if (ep > 1)
                    errors.push_back("--parallel tp cannot be combined with --ep " + std::to_string(ep) +
                                     ": use --parallel hybrid");
                break;                              // --tp 1: one rank, which is one GPU
            case ParallelMode::EP:
                if (tp > 1)
                    errors.push_back("--parallel ep cannot be combined with --tp " + std::to_string(tp) +
                                     ": use --parallel hybrid");
                break;                              // --ep 1: one rank, which is one GPU
            case ParallelMode::Hybrid:
                if (tp < 2 || ep < 2) errors.push_back("--parallel hybrid needs both --tp and --ep at 2 or 4");
                break;
        }
    }
    if (static_cast<unsigned>(config.offload_tier) > static_cast<unsigned>(OffloadTier::NVMe))
        errors.push_back("the offload tier is not one of vram, ram, nvme");
    if (static_cast<unsigned>(config.specdec_kind) > static_cast<unsigned>(SpecDecKind::MTP))
        errors.push_back("the speculative decoding kind is not one of auto, off, dflash2, dfly, dspark, mtp");

    std::vector<int> devices = config.device_ids;
    if (std::any_of(devices.begin(), devices.end(), [](int id) { return id < 0; }))
        errors.push_back("a GPU number cannot be negative");
    std::sort(devices.begin(), devices.end());
    if (std::adjacent_find(devices.begin(), devices.end()) != devices.end())
        errors.push_back("a GPU is named twice");
    if (!devices.empty() && tp_ok && ep_ok) {
        const std::size_t count = devices.size();
        if (config.parallel_mode == ParallelMode::TP && count != static_cast<std::size_t>(tp))
            errors.push_back("--tp " + std::to_string(tp) + " needs " + std::to_string(tp) + " GPUs, " +
                             std::to_string(count) + " are named");
        if (config.parallel_mode == ParallelMode::EP && count != static_cast<std::size_t>(ep))
            errors.push_back("--ep " + std::to_string(ep) + " needs " + std::to_string(ep) + " GPUs, " +
                             std::to_string(count) + " are named");
        if (config.parallel_mode == ParallelMode::Hybrid && count < static_cast<std::size_t>(std::max(tp, ep)))
            errors.push_back("--parallel hybrid with --tp " + std::to_string(tp) + " --ep " + std::to_string(ep) +
                             " needs at least " + std::to_string(std::max(tp, ep)) + " GPUs, " +
                             std::to_string(count) + " are named");
    }
    if (config.cpu_lane_threads < 0) errors.push_back("the CPU lane thread count cannot be negative");
    if (config.specdec_max_draft < 0) errors.push_back("the draft length cannot be negative");
    if (config.max_context < 0)
        errors.push_back("--max-context cannot be negative, got " + std::to_string(config.max_context));

    for (const ControlVecSpec& vec : config.control_vectors) {
        if (vec.path.empty()) {
            errors.push_back("--cvec: a file is expected");
            continue;
        }
        if (!std::isfinite(vec.scale))                  // any finite scale: a negative one steers away
            errors.push_back("--cvec " + vec.path + ": the scale must be a finite number");
        if (vec.layer_begin < 0 || vec.layer_end < -1 || (vec.layer_end != -1 && vec.layer_end < vec.layer_begin))
            errors.push_back("--cvec " + vec.path + ": layers FIRST:LAST need 0 <= FIRST <= LAST, got " +
                             std::to_string(vec.layer_begin) + ":" + std::to_string(vec.layer_end));
        if (check_files && !file_exists(to_path(vec.path)))
            errors.push_back("--cvec: file not found: " + vec.path);
    }
    for (const LoraSpec& item : config.lora_adapters) {
        if (item.path.empty()) {
            errors.push_back("--lora: a file is expected");
            continue;
        }
        if (item.path.find(';') != std::string::npos) {
            errors.push_back("--lora " + item.path + ": a LoRA path cannot contain ';'");
            continue;
        }
        if (!std::isfinite(item.scale))
            errors.push_back("--lora " + item.path + ": the scale must be a finite number");
        check_gguf(errors, "--lora", item.path, check_files);
    }
    check_gguf(errors, "--expert-predictor", config.expert_predictor_path, check_files);
    check_gguf(errors, "--looped-adapter", config.looped_adapter_path, check_files);
    if (!config.router_plugin_spec.empty() && !valid_router_plugin(config.router_plugin_spec))
        errors.push_back("--router-plugin: name or name:arg is expected, got '" + config.router_plugin_spec + "'");

    if (!config.expert_profile_path.empty()) {
        if (check_files && !file_exists(to_path(config.expert_profile_path)))
            errors.push_back("--expert-profile: file not found: " + config.expert_profile_path);
        if (is_expert_profile(config, expert_profile_save_path))
            errors.push_back("--expert-profile is read-only: --expert-profile-save cannot write to the same file (" +
                             config.expert_profile_path + ")");
    }
    if (!config.fitq_path.empty()) {
        if (!config.model_path.empty())
            errors.push_back("conflicting weight sources: --fitq cannot be combined with model_path / --native / --pack");
        if (!config.expert_profile_path.empty())
            errors.push_back("--fitq cannot be combined with --expert-profile");
        if (!config.lora_adapters.empty())
            errors.push_back("--fitq does not support --lora");
        if (!config.looped_adapter_path.empty())
            errors.push_back("--fitq does not support --looped-adapter");
        if (config.vram_hot_slots > 0)
            errors.push_back("--fitq keeps routed experts in compressed FITQ VRAM storage (--expert-cache must be 0)");
        if (config.offload_tier == OffloadTier::RAM)
            errors.push_back("--fitq does not support --offload ram (--ple-io ram); use vram or nvme");
        if (check_files) {
            std::error_code ec;
            if (!fs::exists(to_path(config.fitq_path), ec) || ec)
                errors.push_back("--fitq: path not found: " + config.fitq_path);
        }
    }
    if (check_files) {
        if (!config.vision_path.empty() && !file_exists(to_path(config.vision_path)))
            errors.push_back("the picture reader file is not found: " + config.vision_path);
        if (!config.drafter_path.empty() && !file_exists(to_path(config.drafter_path)))
            errors.push_back("the drafter file is not found: " + config.drafter_path);
    }
    return errors;
}

std::vector<std::string> capability_errors(const ExecutionConfig& config, const ModelCapabilities& model) {
    std::vector<std::string> errors;
    const std::string family = model.family_id.empty() ? std::string("this model") : std::string(model.family_id);
    switch (config.parallel_mode) {
        case ParallelMode::Single: break;
        case ParallelMode::TP:
            if (!model.supports_tp) errors.push_back(family + " does not run tensor parallel (--tp, --parallel tp)");
            break;
        case ParallelMode::EP:
            if (!model.supports_ep) errors.push_back(family + " does not run expert parallel (--ep, --parallel ep)");
            break;
        case ParallelMode::Hybrid:
            if (!model.supports_hybrid_parallel || !model.supports_tp || !model.supports_ep)
                errors.push_back(family + " does not run hybrid parallel (--parallel hybrid)");
            break;
    }
    if (!model.is_moe) {
        const bool spreads_experts =
            config.parallel_mode == ParallelMode::EP || config.parallel_mode == ParallelMode::Hybrid;
        if (spreads_experts && errors.empty())      // not said twice when the mode is refused above
            errors.push_back(family + " has no experts to spread: expert parallel does not apply");
        if (!config.expert_predictor_path.empty())
            errors.push_back(family + " has no experts: --expert-predictor does not apply");
        if (!config.router_plugin_spec.empty())
            errors.push_back(family + " has no expert router: --router-plugin does not apply");
        if (!config.expert_profile_path.empty())
            errors.push_back(family + " has no experts: --expert-profile does not apply");
    }
    return errors;
}

std::vector<std::string> vision_companion_candidates(std::string_view model_path) {
    std::vector<std::string> found;
    if (model_path.empty()) return found;
    std::error_code ec;
    const fs::path model = to_path(model_path);
    const bool model_is_dir = fs::is_directory(model, ec) && !ec;
    fs::path folder = model_is_dir ? model : model.parent_path();
    if (folder.empty()) folder = ".";
    const std::string model_name = model_is_dir ? std::string() : lower(model.filename().string());

    // (group, lower-case name, path): the group is how sure the name is.
    std::vector<std::pair<std::pair<int, std::string>, std::string>> ranked;
    int depth = 0;
    for (const fs::path& dir : {folder, folder / "vision"}) {
        fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            std::error_code entry_ec;
            if (!it->is_regular_file(entry_ec) || entry_ec) continue;
            const std::string name = lower(it->path().filename().string());
            if (name == model_name) continue;
            const bool gguf = iends_with(name, ".gguf");
            int group = -1;
            if (gguf && name.rfind("mmproj", 0) == 0) group = 0;
            else if (gguf && name.find("mmproj") != std::string::npos) group = 1;
            else if (gguf && name.find("vision") != std::string::npos) group = 2;
            else if (iends_with(name, ".strata") && name.find("vision") != std::string::npos) group = 3;
            if (group < 0) continue;
            ranked.push_back({{group * 2 + depth, name}, it->path().string()});
        }
        ec.clear();
        ++depth;
    }
    std::sort(ranked.begin(), ranked.end());
    found.reserve(ranked.size());
    for (auto& item : ranked) found.push_back(std::move(item.second));
    return found;
}

std::string discover_vision_companion(std::string_view model_path) {
    std::vector<std::string> found = vision_companion_candidates(model_path);
    return found.empty() ? std::string() : std::move(found.front());
}

} // namespace tundra::core
