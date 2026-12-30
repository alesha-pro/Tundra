// From a config and a model to an adapter and a session. See adapter_registry.hpp.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "strata/artifact/fitq_probe.hpp"
#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/cli_parser.hpp"

namespace tundra::core {

namespace {

// A reader of the little-endian GGUF header that never trusts a length it reads.
class GgufReader {
public:
    explicit GgufReader(const std::filesystem::path& path) : in_(path, std::ios::binary) {}

    bool good() const { return in_.good(); }

    template <typename T>
    bool read(T& out) {
        std::array<unsigned char, sizeof(T)> raw{};
        if (!in_.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) return false;
        std::uint64_t value = 0;
        for (std::size_t i = 0; i < raw.size(); ++i) value |= static_cast<std::uint64_t>(raw[i]) << (8 * i);
        out = static_cast<T>(value);
        return true;
    }

    bool skip(std::uint64_t bytes) {
        if (bytes > kMaxSkip) return false;
        in_.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
        return in_.good();
    }

    bool read_string(std::string& out, std::uint64_t max_length) {
        std::uint64_t length = 0;
        if (!read(length) || length > max_length) return false;
        out.resize(static_cast<std::size_t>(length));
        return length == 0 || static_cast<bool>(in_.read(out.data(), static_cast<std::streamsize>(length)));
    }

    bool skip_string() {
        std::uint64_t length = 0;
        return read(length) && skip(length);
    }

    // Skips one value of a GGUF metadata type. False: the file is cut short or not GGUF.
    bool skip_value(std::uint32_t type, int depth = 0) {
        switch (type) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3: return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: return skip_string();
            case 9: {
                std::uint32_t element = 0;
                std::uint64_t count = 0;
                if (depth > 4 || !read(element) || !read(count) || count > kMaxElements) return false;
                if (const std::uint64_t width = fixed_width(element)) return skip(count * width);
                for (std::uint64_t i = 0; i < count; ++i)
                    if (!skip_value(element, depth + 1)) return false;
                return true;
            }
            default: return false;
        }
    }

private:
    static std::uint64_t fixed_width(std::uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }

    static constexpr std::uint64_t kMaxSkip = std::uint64_t{1} << 40;
    static constexpr std::uint64_t kMaxElements = std::uint64_t{1} << 28;
    std::ifstream in_;
};

std::string join(const std::vector<std::string>& items) {
    std::string out;
    for (const std::string& item : items) {
        if (!out.empty()) out += ", ";
        out += item;
    }
    return out.empty() ? std::string("none") : out;
}

// Settles `route.config` for the adapter already chosen in `route.adapter`.
void settle(SessionRoute& route) {
    const ModelCapabilities model = route.adapter->capabilities();
    route.capabilities = model;
    ExecutionConfig& config = route.config;

    for (std::string& error : capability_errors(config, model)) route.errors.push_back(std::move(error));
    config.specdec_kind = resolve_specdec(config.specdec_kind, model);

    const std::string family = model.family_id.empty() ? std::string("this model") : std::string(model.family_id);
    if (!model.supports_vision && !config.vision_path.empty())
        route.warnings.push_back(family + " does not read pictures: the picture reader file is not used");
    route.enabled = enabled_capabilities(config.defaults, model);
    config.defaults = {route.enabled.vision, route.enabled.prompt_cache, route.enabled.tools, route.enabled.thinking};
    if (!route.enabled.vision)
        config.vision_path.clear();
    else if (config.vision_path.empty())
        config.vision_path = discover_vision_companion(
            !config.fitq_path.empty() ? config.fitq_path : config.model_path);
}

// The checks that need no adapter. The mode follows the degrees when the caller
// set degrees and left the mode alone.
void prepare(SessionRoute& route, const ExecutionConfig& requested) {
    route.config = requested;
    if (route.config.parallel_mode == ParallelMode::Single)
        route.config.parallel_mode = derive_parallel_mode(route.config.tp_degree, route.config.ep_degree);
    route.errors = validate(route.config, false);
}

} // namespace

std::optional<std::string> read_gguf_architecture(std::string_view path) {
    std::error_code ec;
    const std::filesystem::path file{std::string(path)};
    if (path.empty() || !std::filesystem::is_regular_file(file, ec) || ec) return std::nullopt;
    GgufReader reader(file);
    std::uint32_t magic = 0, version = 0;
    std::uint64_t tensors = 0, entries = 0;
    if (!reader.good() || !reader.read(magic) || magic != 0x46554747u) return std::nullopt;   // "GGUF"
    if (!reader.read(version) || version < 2 || version > 0xFFFFu) return std::nullopt;        // 1: 32-bit lengths, gone
    if (!reader.read(tensors) || !reader.read(entries)) return std::nullopt;
    std::string key;
    for (std::uint64_t i = 0; i < entries && i < 65536; ++i) {
        std::uint32_t type = 0;
        if (!reader.read_string(key, 4096) || !reader.read(type)) return std::nullopt;
        if (key == "general.architecture") {
            std::string value;
            if (type != 8 || !reader.read_string(value, 4096) || value.empty()) return std::nullopt;
            return value;
        }
        if (!reader.skip_value(type)) return std::nullopt;
    }
    return std::nullopt;
}

std::optional<std::string> read_fitq_architecture(std::string_view path) {
    strata::artifact::fitq::FitqProbeResult probe;
    if (!strata::artifact::fitq::probe_fitq_path(path, probe) || !probe.is_fitq || probe.model_type.empty()) {
        return std::nullopt;
    }
    return probe.model_type;
}

SessionRoute route_session(const ExecutionConfig& requested, std::string_view family_hint,
                           const AdapterRegistry& registry) {
    SessionRoute route;
    prepare(route, requested);
    const bool fitq_opt_in = !route.config.fitq_path.empty();
    const std::string& target_path = fitq_opt_in ? route.config.fitq_path : route.config.model_path;
    if (fitq_opt_in) {
        if (const auto farch = read_fitq_architecture(route.config.fitq_path)) {
            route.gguf_arch = *farch;
        } else {
            route.errors.push_back("--fitq path '" + route.config.fitq_path +
                                   "' is not a valid FITQ 2.0 checkpoint (expected fitq_manifest.json with version 2)");
            return route;
        }
    } else if (const auto arch = read_gguf_architecture(route.config.model_path)) {
        route.gguf_arch = *arch;
    }

    if (!family_hint.empty()) {
        route.adapter = registry.find_by_family(family_hint);
        if (!route.adapter) {
            route.errors.push_back("no adapter is registered for the family '" + std::string(family_hint) +
                                   "' (registered: " + join(registry.families()) + ")");
            return route;
        }
        if (!target_path.empty() && !route.adapter->probe_gguf(route.gguf_arch, target_path))
            route.warnings.push_back("the '" + std::string(family_hint) + "' adapter does not recognise " +
                                     target_path + ": it is used because it was named");
    } else {
        if (target_path.empty()) {
            route.errors.emplace_back("no model is named, so no adapter can be chosen");
            return route;
        }
        const std::vector<IModelAdapter*> matches = registry.probe_all(route.gguf_arch, target_path);
        if (matches.empty()) {
            route.errors.push_back("no adapter recognises " + target_path +
                                   (route.gguf_arch.empty() ? std::string() : " (architecture '" + route.gguf_arch + "')") +
                                   " (registered: " + join(registry.families()) + ")");
            return route;
        }
        route.adapter = matches.front();
        if (matches.size() > 1) {
            std::vector<std::string> names;
            for (IModelAdapter* adapter : matches) names.emplace_back(adapter->capabilities().family_id);
            route.warnings.push_back("several adapters recognise " + target_path + " (" + join(names) +
                                     "): the first is used");
        }
    }
    settle(route);
    return route;
}

SessionRoute route_session(const ExecutionConfig& requested, IModelAdapter& adapter) {
    SessionRoute route;
    prepare(route, requested);
    if (!route.config.fitq_path.empty()) {
        if (const auto farch = read_fitq_architecture(route.config.fitq_path)) {
            route.gguf_arch = *farch;
        } else {
            route.errors.push_back("--fitq path '" + route.config.fitq_path +
                                   "' is not a valid FITQ 2.0 checkpoint (expected fitq_manifest.json with version 2)");
            return route;
        }
    } else if (const auto arch = read_gguf_architecture(route.config.model_path)) {
        route.gguf_arch = *arch;
    }
    route.adapter = &adapter;
    settle(route);
    return route;
}

std::unique_ptr<IModelSession> open_session(const SessionRoute& route, RuntimeContext context) {
    if (!route.ok()) return nullptr;
    context.config = &route.config;
    return route.adapter->create_session(context);
}

} // namespace tundra::core
