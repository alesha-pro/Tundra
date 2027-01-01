// The unified command line and environment parser. See cli_parser.hpp for the grammar.
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>

#include "tundra/core/capabilities.hpp"
#include "tundra/core/cli_parser.hpp"
#include "tundra/core/lora.hpp"
#include "text.hpp"

namespace tundra::core {
using detail::iequals;
using detail::parse_int;
using detail::parse_number;
using detail::trim;

namespace {

constexpr std::string_view kBrandPrefix = "TUNDRA_";
constexpr std::string_view kLegacyPrefix = "STRATA_";

struct EnvValue {
    std::string name;    // the variable that was set
    std::string value;
};

// TUNDRA_<suffix>, then STRATA_<suffix>. An empty value counts as not set.
std::optional<EnvValue> read_env(const EnvLookup& env, std::string_view suffix) {
    if (!env) return std::nullopt;
    for (std::string_view prefix : {kBrandPrefix, kLegacyPrefix}) {
        std::string name = std::string(prefix) + std::string(suffix);
        if (std::optional<std::string> value = env(name); value && !trim(*value).empty())
            return EnvValue{std::move(name), std::string(trim(*value))};
    }
    return std::nullopt;
}

// The capability a --no-... flag or a TUNDRA_DISABLE entry names, or nullptr.
bool CapabilityDefaults::* capability_named(std::string_view name) noexcept {
    if (iequals(name, "vision")) return &CapabilityDefaults::vision;
    if (iequals(name, "prompt-cache") || iequals(name, "prompt_cache")) return &CapabilityDefaults::prompt_cache;
    if (iequals(name, "tools")) return &CapabilityDefaults::tools;
    if (iequals(name, "thinking")) return &CapabilityDefaults::thinking;
    return nullptr;
}

bool looks_like_count(std::string_view text) noexcept {
    int value = 0;
    return parse_int(text, value);
}

bool is_path_separator(char c) noexcept { return c == '/' || c == '\\'; }

// The setters report into `errors` with the name the user typed: a flag or a variable.
struct Setter {
    ExecutionConfig& config;
    std::vector<std::string>& errors;

    void fail(std::string_view origin, const std::string& message) {
        errors.push_back(std::string(origin) + ": " + message);
    }

    bool degree(std::string_view origin, std::string_view text, int& out) {
        int value = 0;
        if (!parse_int(text, value) || !is_valid_parallel_degree(value)) {
            fail(origin, "1, 2 or 4 is expected, got '" + std::string(text) + "'");
            return false;
        }
        out = value;
        return true;
    }

    bool offload(std::string_view origin, std::string_view text) {
        const auto tier = parse_offload_tier(text);
        if (!tier) return fail(origin, "vram, ram or nvme is expected, got '" + std::string(text) + "'"), false;
        config.offload_tier = *tier;
        return true;
    }

    bool specdec(std::string_view origin, std::string_view text) {
        const auto kind = parse_specdec_kind(text);
        if (!kind)
            return fail(origin, "auto, dflash2, dfly, dspark, mtp or off is expected, got '" + std::string(text) + "'"),
                   false;
        config.specdec_kind = *kind;
        return true;
    }

    // Tokens of context: a whole number, 0 or more. 0 keeps the model's own default.
    bool context(std::string_view origin, std::string_view text) {
        int value = 0;
        if (!parse_int(trim(text), value) || value < 0) {
            fail(origin, "a number of tokens, 0 or more, is expected, got '" + std::string(trim(text)) + "'");
            return false;
        }
        config.max_context = value;
        return true;
    }

    bool control_vec(std::string_view origin, std::string_view text) {
        ControlVecSpec spec;
        std::string error;
        if (!parse_control_vec(text, spec, error)) return fail(origin, error), false;
        config.control_vectors.push_back(std::move(spec));
        return true;
    }

    bool lora_spec(std::string_view origin, std::string_view text) {
        LoraSpec spec;
        std::string error;
        if (!parse_lora_spec(text, spec, error)) return fail(origin, error), false;
        config.lora_adapters.push_back(std::move(spec));
        return true;
    }

    // "FIRST:LAST" of a control vector's layers. LAST -1 is the model's last layer.
    static bool layer_range(std::string_view text, int& first, int& last) {
        const std::size_t colon = text.find(':');
        if (colon == std::string_view::npos) return false;
        int a = 0, b = -1;
        if (!parse_int(trim(text.substr(0, colon)), a) || !parse_int(trim(text.substr(colon + 1)), b)) return false;
        if (a < 0 || b < -1 || (b != -1 && b < a)) return false;
        first = a, last = b;
        return true;
    }

    // TUNDRA_CVEC_LAYERS: one "FIRST:LAST" for each entry of TUNDRA_CVEC, in the
    // same order, ';' between them. An empty entry keeps every layer.
    void control_vec_layers(std::string_view origin, std::string_view list, std::size_t first_vector) {
        std::size_t at = first_vector;
        while (true) {
            const std::size_t cut = list.find(';');
            const std::string_view item = trim(list.substr(0, cut));
            if (!item.empty()) {
                int first = 0, last = -1;
                if (at >= config.control_vectors.size())
                    fail(origin, "more layer ranges than control vectors");
                else if (!layer_range(item, first, last))
                    fail(origin, "FIRST:LAST with 0 <= FIRST <= LAST is expected, got '" + std::string(item) + "'");
                else
                    config.control_vectors[at].layer_begin = first, config.control_vectors[at].layer_end = last;
            }
            if (cut == std::string_view::npos) break;
            list = list.substr(cut + 1);
            ++at;
        }
    }

    // "vision,tools": each named capability is switched off.
    void disable(std::string_view origin, std::string_view list) {
        while (!list.empty()) {
            const std::size_t cut = list.find(',');
            const std::string_view name = trim(list.substr(0, cut));
            list = cut == std::string_view::npos ? std::string_view{} : list.substr(cut + 1);
            if (name.empty()) continue;
            if (const auto member = capability_named(name))
                config.defaults.*member = false;
            else
                fail(origin, "vision, prompt-cache, tools or thinking is expected, got '" + std::string(name) + "'");
        }
    }
};

} // namespace

bool parse_control_vec(std::string_view text, ControlVecSpec& out, std::string& error) {
    text = trim(text);
    if (text.empty()) {
        error = "a file is expected";
        return false;
    }
    ControlVecSpec spec;
    std::string_view path = text;
    const std::size_t colon = text.rfind(':');
    if (colon != std::string_view::npos) {
        const std::string_view head = text.substr(0, colon), tail = text.substr(colon + 1);
        const bool drive = head.size() == 1 && ((head[0] >= 'a' && head[0] <= 'z') || (head[0] >= 'A' && head[0] <= 'Z'));
        bool tail_is_path = false;
        for (char c : tail) tail_is_path = tail_is_path || is_path_separator(c);
        double scale = 0.0;
        const bool tail_is_number = !tail.empty() && parse_number(tail, scale);
        if (!tail_is_path && !(drive && !tail_is_number)) {     // not C:\dir\vec.gguf, not C:vec.gguf
            if (!tail_is_number) {
                error = "the scale after ':' must be a number, got '" + std::string(tail) + "'";
                return false;
            }
            // Any finite number: a negative scale steers away from the direction.
            if (!std::isfinite(scale) || !std::isfinite(static_cast<float>(scale))) {
                error = "the scale must be a finite number, got '" + std::string(tail) + "'";
                return false;
            }
            spec.scale = static_cast<float>(scale);
            spec.scale_explicit = true;
            path = head;
        }
    }
    if (path.empty()) {
        error = "a file is expected before ':'";
        return false;
    }
    spec.path = std::string(path);
    out = std::move(spec);
    return true;
}

bool parse_lora_spec(std::string_view text, LoraSpec& out, std::string& error) {
    LoraSpec spec;
    if (!parse_lora_arg(text, spec.path, spec.scale, spec.scale_explicit, error)) {
        return false;
    }
    out = std::move(spec);
    return true;
}

EnvLookup process_environment() {
    return [](std::string_view name) -> std::optional<std::string> {
        const char* value = std::getenv(std::string(name).c_str());
        if (!value) return std::nullopt;
        return std::string(value);
    };
}

ParseResult parse_cli(std::span<const std::string_view> args, const EnvLookup& env, const ParseOptions& options) {
    ParseResult result;
    ExecutionConfig& config = result.config;
    Setter set{config, result.errors};

    bool have_mode = false, have_tp = false, have_ep = false, have_offload = false, have_predictor = false;
    bool have_cvec = false, have_cvec_start = false, have_cvec_gate = false, have_cvec_deadline = false;
    bool have_lora = false;
    bool have_specdec = false, have_router = false, have_looped = false, have_context = false;
    bool no_vision = false, no_prompt_cache = false, no_tools = false, no_thinking = false;
    std::string profile_save;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view token = args[i];
        if (token == "--") {                        // the rest is the family's, word for word
            for (; i < args.size(); ++i) result.passthrough.emplace_back(args[i]);
            break;
        }
        std::string_view flag = token;
        std::optional<std::string_view> inline_value;
        if (token.size() > 2 && token.substr(0, 2) == "--") {
            if (const std::size_t eq = token.find('='); eq != std::string_view::npos) {
                flag = token.substr(0, eq);
                inline_value = token.substr(eq + 1);
            }
        }

        // The value of a flag: after '=', or the next word unless that is another flag.
        const auto value = [&](std::string_view& out) -> bool {
            if (inline_value) {
                out = *inline_value;
            } else if (i + 1 < args.size() && args[i + 1].substr(0, 2) != "--") {
                out = args[++i];
            } else {
                result.errors.push_back(std::string(flag) + ": a value is expected");
                return false;
            }
            if (trim(out).empty()) {
                result.errors.push_back(std::string(flag) + ": a value is expected");
                return false;
            }
            return true;
        };
        const auto path_value = [&](std::string& out, bool& seen) {
            std::string_view text;
            if (value(text)) out = std::string(trim(text)), seen = true;
        };

        std::string_view text;
        if (flag == "--parallel") {
            const std::string_view next =
                inline_value ? *inline_value : (i + 1 < args.size() ? args[i + 1] : std::string_view{});
            if (const auto mode = parse_parallel_mode(next)) {
                if (!inline_value) ++i;
                config.parallel_mode = *mode;
                have_mode = true;
            } else if (looks_like_count(next)) {    // the family's own "--parallel N": requests at once
                result.passthrough.emplace_back(token);
                if (!inline_value) result.passthrough.emplace_back(args[++i]);
            } else if (value(text)) {
                set.fail("--parallel", "tp, ep or hybrid is expected, got '" + std::string(text) + "'");
            }
        } else if (flag == "--tp") {
            if (value(text)) have_tp = set.degree("--tp", text, config.tp_degree) || have_tp;
        } else if (flag == "--ep") {
            if (value(text)) have_ep = set.degree("--ep", text, config.ep_degree) || have_ep;
        } else if (flag == "--offload") {
            if (value(text)) have_offload = set.offload("--offload", text) || have_offload;
        } else if (flag == "--specdec") {
            if (value(text)) have_specdec = set.specdec("--specdec", text) || have_specdec;
        } else if (flag == "--expert-predictor") {
            path_value(config.expert_predictor_path, have_predictor);
        } else if (flag == "--looped-adapter") {
            path_value(config.looped_adapter_path, have_looped);
        } else if (flag == "--router-plugin") {
            path_value(config.router_plugin_spec, have_router);
        } else if (flag == "--cvec") {
            if (value(text)) {
                have_cvec = true;                   // the command line replaces TUNDRA_CVEC, even when wrong
                set.control_vec("--cvec", text);
            }
        } else if (flag == "--lora") {
            if (value(text)) {
                have_lora = true;                   // the command line replaces TUNDRA_LORA, even when wrong
                set.lora_spec("--lora", text);
            }
        } else if (flag == "--cvec-scale") {
            if (!value(text)) continue;
            double scale = 0.0;
            if (config.control_vectors.empty())
                set.fail("--cvec-scale", "it follows the --cvec it belongs to");
            else if (!parse_number(text, scale) || !std::isfinite(scale) || !std::isfinite(static_cast<float>(scale)))
                set.fail("--cvec-scale", "a finite number is expected, got '" + std::string(text) + "'");
            else {
                config.control_vectors.back().scale = static_cast<float>(scale);
                config.control_vectors.back().scale_explicit = true;
            }
        } else if (flag == "--cvec-start") {
            if (!value(text)) continue;
            have_cvec_start = true;
            int n = 0;
            if (!parse_int(text, n) || n < 0)
                set.fail("--cvec-start", "a non-negative integer is expected, got '" + std::string(text) + "'");
            else {
                config.cvec_start = n;
                config.cvec_start_explicit = true;
            }
        } else if (flag == "--cvec-gate") {
            if (!value(text)) continue;
            have_cvec_gate = true;
            std::string low = detail::lower(trim(text));
            if (low == "think" || low == "to=self" || low == "self" ||
                low == "content_thinking" || low == "<|content_thinking|>" ||
                low == "<think>" || low == "[think]") {
                config.cvec_gate = "think";
                config.cvec_gate_explicit = true;
            } else if (low == "always") {
                config.cvec_gate = "always";
                config.cvec_gate_explicit = true;
            } else {
                set.fail("--cvec-gate", "think or always is expected, got '" + std::string(text) + "'");
            }
        } else if (flag == "--cvec-deadline") {
            if (!value(text)) continue;
            have_cvec_deadline = true;
            int n = 0;
            if (!parse_int(text, n) || n < 0)
                set.fail("--cvec-deadline", "a non-negative integer is expected, got '" + std::string(text) + "'");
            else {
                config.cvec_deadline = n;
                config.cvec_deadline_explicit = true;
            }
        } else if (flag == "--cvec-layers") {
            if (!value(text)) continue;
            int first = 0, last = -1;
            bool parsed = false;
            if (text.find(':') != std::string_view::npos) {
                parsed = Setter::layer_range(text, first, last);
            } else if (!inline_value && i + 1 < args.size() && parse_int(text, first) && parse_int(args[i + 1], last)) {
                ++i;                                // the two-word form: --cvec-layers FIRST LAST
                parsed = true;
            }
            if (config.control_vectors.empty())
                set.fail("--cvec-layers", "it follows the --cvec it belongs to");
            else if (!parsed || first < 0 || last < -1 || (last != -1 && last < first))
                set.fail("--cvec-layers", "FIRST:LAST with 0 <= FIRST <= LAST is expected, got '" + std::string(text) + "'");
            else
                config.control_vectors.back().layer_begin = first, config.control_vectors.back().layer_end = last;
        } else if (flag == "--expert-profile") {    // recorded, and left for the family that loads it
            result.passthrough.emplace_back(token);
            if (inline_value) {
                config.expert_profile_path = std::string(trim(*inline_value));
            } else if (i + 1 < args.size() && args[i + 1].substr(0, 2) != "--") {
                result.passthrough.emplace_back(args[++i]);
                config.expert_profile_path = std::string(trim(args[i]));
            }
            if (config.expert_profile_path.empty()) set.fail("--expert-profile", "a file is expected");
        } else if (flag == "--max-context" || flag == "--context") {
            // Recorded, and left for the family: each engine takes its context under its own flag.
            result.passthrough.emplace_back(token);
            have_context = true;                    // the command line replaces TUNDRA_MAX_CONTEXT, even when wrong
            if (inline_value) {
                set.context(flag, *inline_value);
            } else if (i + 1 < args.size() && args[i + 1].substr(0, 2) != "--") {
                result.passthrough.emplace_back(args[++i]);
                set.context(flag, args[i]);
            } else {
                set.fail(flag, "a value is expected");
            }
        } else if (flag == "--expert-profile-save") {
            result.passthrough.emplace_back(token);
            if (inline_value) {
                profile_save = std::string(trim(*inline_value));
            } else if (i + 1 < args.size() && args[i + 1].substr(0, 2) != "--") {
                result.passthrough.emplace_back(args[++i]);
                profile_save = std::string(trim(args[i]));
            }
        } else if (token == "--no-vision") {
            no_vision = true;
        } else if (token == "--no-prompt-cache") {
            no_prompt_cache = true;
        } else if (token == "--no-tools") {
            no_tools = true;
        } else if (token == "--no-thinking") {
            no_thinking = true;
        } else {
            result.passthrough.emplace_back(token);
        }
    }

    if (options.read_environment && env) {
        if (!have_mode) {
            if (const auto v = read_env(env, "PARALLEL")) {
                if (const auto mode = parse_parallel_mode(v->value))
                    config.parallel_mode = *mode, have_mode = true;
                else
                    set.fail(v->name, "tp, ep or hybrid is expected, got '" + v->value + "'");
            }
        }
        if (!have_tp)
            if (const auto v = read_env(env, "TP")) have_tp = set.degree(v->name, v->value, config.tp_degree);
        if (!have_ep)
            if (const auto v = read_env(env, "EP")) have_ep = set.degree(v->name, v->value, config.ep_degree);
        if (!have_offload)
            if (const auto v = read_env(env, "OFFLOAD")) set.offload(v->name, v->value);
        if (!have_specdec)
            if (const auto v = read_env(env, "SPECDEC")) set.specdec(v->name, v->value);
        if (!have_predictor)
            if (const auto v = read_env(env, "EXPERT_PREDICTOR")) config.expert_predictor_path = v->value;
        if (!have_looped)
            if (const auto v = read_env(env, "LOOPED_ADAPTER")) config.looped_adapter_path = v->value;
        if (!have_router)
            if (const auto v = read_env(env, "ROUTER_PLUGIN")) config.router_plugin_spec = v->value;
        if (!have_cvec) {
            if (const auto v = read_env(env, "CVEC")) {
                // An entry that fails still takes its place, so the layer ranges below stay aligned.
                const std::size_t first_vector = config.control_vectors.size();
                bool every_entry_read = true;
                std::string_view rest = v->value;
                while (!rest.empty()) {
                    const std::size_t cut = rest.find(';');
                    const std::string_view item = trim(rest.substr(0, cut));
                    if (!item.empty()) every_entry_read = set.control_vec(v->name, item) && every_entry_read;
                    rest = cut == std::string_view::npos ? std::string_view{} : rest.substr(cut + 1);
                }
                const auto scale_flags = read_env(env, "CVEC_SCALE_FLAG");
                if (every_entry_read) {
                    if (!scale_flags) {
                        for (std::size_t idx = first_vector; idx < config.control_vectors.size(); ++idx) {
                            if (config.control_vectors[idx].scale == 1.0f) {
                                config.control_vectors[idx].scale_explicit = false;
                            }
                        }
                    } else {
                        std::string_view sf = scale_flags->value;
                        std::size_t idx = first_vector;
                        while (!sf.empty() && idx < config.control_vectors.size()) {
                            const std::size_t cut = sf.find(';');
                            const std::string_view item = trim(sf.substr(0, cut));
                            if (item == "1") config.control_vectors[idx].scale_explicit = true;
                            else if (item == "0" && config.control_vectors[idx].scale == 1.0f)
                                config.control_vectors[idx].scale_explicit = false;
                            ++idx;
                            sf = cut == std::string_view::npos ? std::string_view{} : sf.substr(cut + 1);
                        }
                    }
                    if (const auto layers = read_env(env, "CVEC_LAYERS"))
                        set.control_vec_layers(layers->name, layers->value, first_vector);
                }
            } else if (const auto layers = read_env(env, "CVEC_LAYERS")) {
                set.fail(layers->name, "it names layers of TUNDRA_CVEC, which is not set");
            }
        }
        if (!have_lora) {
            if (const auto v = read_env(env, "LORA")) {
                const std::size_t first_lora = config.lora_adapters.size();
                bool every_entry_read = true;
                std::string_view rest = v->value;
                while (!rest.empty()) {
                    const std::size_t cut = rest.find(';');
                    const std::string_view item = trim(rest.substr(0, cut));
                    if (!item.empty()) every_entry_read = set.lora_spec(v->name, item) && every_entry_read;
                    rest = cut == std::string_view::npos ? std::string_view{} : rest.substr(cut + 1);
                }
                const auto scale_flags = read_env(env, "LORA_SCALE_FLAG");
                if (every_entry_read) {
                    if (!scale_flags) {
                        for (std::size_t idx = first_lora; idx < config.lora_adapters.size(); ++idx) {
                            if (config.lora_adapters[idx].scale == 1.0f) {
                                config.lora_adapters[idx].scale_explicit = false;
                            }
                        }
                    } else {
                        std::string_view sf = scale_flags->value;
                        std::size_t idx = first_lora;
                        while (!sf.empty() && idx < config.lora_adapters.size()) {
                            const std::size_t cut = sf.find(';');
                            const std::string_view item = trim(sf.substr(0, cut));
                            if (item == "1") config.lora_adapters[idx].scale_explicit = true;
                            else if (item == "0" && config.lora_adapters[idx].scale == 1.0f)
                                config.lora_adapters[idx].scale_explicit = false;
                            ++idx;
                            sf = cut == std::string_view::npos ? std::string_view{} : sf.substr(cut + 1);
                        }
                    }
                    if (const auto lscale = read_env(env, "LORA_SCALE")) {
                        std::vector<float> vals;
                        std::string serr;
                        if (!parse_lora_scales_delim(lscale->value, ';', vals, serr)) {
                            set.fail(lscale->name, serr);
                        } else {
                            const std::size_t cnt = config.lora_adapters.size() - first_lora;
                            if (cnt > 0u && vals.size() != 1u && vals.size() != cnt) {
                                set.fail(lscale->name, "expected 1 or " + std::to_string(cnt) +
                                                           " scale value(s), got " + std::to_string(vals.size()));
                            } else {
                                for (std::size_t i = 0; i < cnt; ++i) {
                                    LoraSpec& item = config.lora_adapters[first_lora + i];
                                    if (!item.scale_explicit) {
                                        item.scale = vals.size() == 1u ? vals[0] : vals[i];
                                        item.scale_explicit = true;
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (const auto lscale = read_env(env, "LORA_SCALE")) {
                set.fail(lscale->name, "it sets a scale for TUNDRA_LORA, which is not set");
            }
        }
        if (!have_cvec_start) {
            if (const auto v = read_env(env, "CVEC_START")) {
                int n = 0;
                if (!parse_int(v->value, n) || n < 0)
                    set.fail(v->name, "a non-negative integer is expected, got '" + v->value + "'");
                else {
                    config.cvec_start = n;
                    config.cvec_start_explicit = true;
                }
            }
        }
        if (!have_cvec_gate) {
            if (const auto v = read_env(env, "CVEC_GATE")) {
                const std::string low = detail::lower(trim(v->value));
                if (low == "think" || low == "to=self" || low == "self" ||
                    low == "content_thinking" || low == "<|content_thinking|>" ||
                    low == "<think>" || low == "[think]") {
                    config.cvec_gate = "think";
                    config.cvec_gate_explicit = true;
                } else if (low == "always") {
                    config.cvec_gate = "always";
                    config.cvec_gate_explicit = true;
                } else {
                    set.fail(v->name, "think or always is expected, got '" + v->value + "'");
                }
            }
        }
        if (!have_cvec_deadline) {
            if (const auto v = read_env(env, "CVEC_DEADLINE")) {
                int n = 0;
                if (!parse_int(v->value, n) || n < 0)
                    set.fail(v->name, "a non-negative integer is expected, got '" + v->value + "'");
                else {
                    config.cvec_deadline = n;
                    config.cvec_deadline_explicit = true;
                }
            }
        }
        if (!have_context)
            if (const auto v = read_env(env, "MAX_CONTEXT")) set.context(v->name, v->value);
        if (const auto v = read_env(env, "DISABLE")) set.disable(v->name, v->value);
    }
    if (no_vision) config.defaults.vision = false;
    if (no_prompt_cache) config.defaults.prompt_cache = false;
    if (no_tools) config.defaults.tools = false;
    if (no_thinking) config.defaults.thinking = false;

    result.parallel_mode_explicit = have_mode;
    if (!have_mode) config.parallel_mode = derive_parallel_mode(config.tp_degree, config.ep_degree);
    // One rank is one GPU: "--parallel tp --tp 1" and "--parallel ep --ep 1" name the single mode.
    if (have_mode && config.tp_degree == 1 && config.ep_degree == 1 &&
        (config.parallel_mode == ParallelMode::TP || config.parallel_mode == ParallelMode::EP))
        config.parallel_mode = ParallelMode::Single;

    // A value that failed above is reported once: validate() checks the rest.
    if (result.errors.empty()) result.errors = validate(config, options.check_files, profile_save);
    return result;
}

ParseResult parse_cli(int argc, const char* const* argv, const ParseOptions& options) {
    std::vector<std::string_view> args;
    for (int i = 1; i < argc; ++i)
        if (argv[i]) args.emplace_back(argv[i]);
    return parse_cli(std::span<const std::string_view>(args), process_environment(), options);
}

std::vector<std::string> to_argv(const ExecutionConfig& config) {
    std::vector<std::string> argv;
    const auto add = [&](std::string_view flag, std::string value) {
        argv.emplace_back(flag);
        argv.push_back(std::move(value));
    };
    if (config.parallel_mode != ParallelMode::Single) add("--parallel", std::string(to_string(config.parallel_mode)));
    if (config.tp_degree != 1) add("--tp", std::to_string(config.tp_degree));
    if (config.ep_degree != 1) add("--ep", std::to_string(config.ep_degree));
    if (config.offload_tier != OffloadTier::VRAM) add("--offload", std::string(to_string(config.offload_tier)));
    if (!config.expert_predictor_path.empty()) add("--expert-predictor", config.expert_predictor_path);
    for (const ControlVecSpec& vec : config.control_vectors) {
        add("--cvec", (vec.scale_explicit || vec.scale != 1.0f)
                          ? (vec.path + ":" + detail::format_float(vec.scale))
                          : vec.path);
        if (vec.layer_begin != 0 || vec.layer_end != -1)
            add("--cvec-layers", std::to_string(vec.layer_begin) + ":" + std::to_string(vec.layer_end));
    }
    if (config.cvec_start_explicit || config.cvec_start != 1024)
        add("--cvec-start", std::to_string(config.cvec_start));
    if (config.cvec_gate_explicit || (!config.cvec_gate.empty() && config.cvec_gate != "think"))
        add("--cvec-gate", config.cvec_gate);
    if (config.cvec_deadline_explicit || config.cvec_deadline != 0)
        add("--cvec-deadline", std::to_string(config.cvec_deadline));
    for (const LoraSpec& item : config.lora_adapters) {
        add("--lora", (item.scale_explicit || item.scale != 1.0f)
                          ? (item.path + ":" + detail::format_float(item.scale))
                          : item.path);
    }
    if (config.specdec_kind != SpecDecKind::Auto) add("--specdec", std::string(to_string(config.specdec_kind)));
    if (!config.router_plugin_spec.empty()) add("--router-plugin", config.router_plugin_spec);
    if (!config.looped_adapter_path.empty()) add("--looped-adapter", config.looped_adapter_path);
    if (!config.expert_profile_path.empty()) add("--expert-profile", config.expert_profile_path);
    if (config.max_context > 0) add("--max-context", std::to_string(config.max_context));
    if (!config.defaults.vision) argv.emplace_back("--no-vision");
    if (!config.defaults.prompt_cache) argv.emplace_back("--no-prompt-cache");
    if (!config.defaults.tools) argv.emplace_back("--no-tools");
    if (!config.defaults.thinking) argv.emplace_back("--no-thinking");
    return argv;
}

std::vector<std::pair<std::string, std::string>> to_environment(const ExecutionConfig& config) {
    std::vector<std::pair<std::string, std::string>> vars;
    const auto add = [&](std::string_view suffix, std::string value) {
        vars.emplace_back(std::string(kBrandPrefix) + std::string(suffix), std::move(value));
    };
    if (config.parallel_mode != ParallelMode::Single) add("PARALLEL", std::string(to_string(config.parallel_mode)));
    if (config.tp_degree != 1) add("TP", std::to_string(config.tp_degree));
    if (config.ep_degree != 1) add("EP", std::to_string(config.ep_degree));
    if (config.offload_tier != OffloadTier::VRAM) add("OFFLOAD", std::string(to_string(config.offload_tier)));
    if (!config.expert_predictor_path.empty()) add("EXPERT_PREDICTOR", config.expert_predictor_path);
    if (!config.control_vectors.empty()) {
        std::string joined, layers, scale_flags;
        bool ranged = false;
        bool emit_scale_flags = false;
        for (const ControlVecSpec& vec : config.control_vectors) {
            if (!joined.empty()) joined += ';', layers += ';', scale_flags += ';';
            joined += vec.path + ":" + detail::format_float(vec.scale);
            scale_flags += vec.scale_explicit ? '1' : '0';
            if (vec.scale_explicit && vec.scale == 1.0f) emit_scale_flags = true;
            if (vec.layer_begin != 0 || vec.layer_end != -1) {
                layers += std::to_string(vec.layer_begin) + ":" + std::to_string(vec.layer_end);
                ranged = true;
            }
        }
        add("CVEC", std::move(joined));
        if (emit_scale_flags) add("CVEC_SCALE_FLAG", std::move(scale_flags));
        if (ranged) add("CVEC_LAYERS", std::move(layers));
    }
    if (config.cvec_start_explicit || config.cvec_start != 1024)
        add("CVEC_START", std::to_string(config.cvec_start));
    if (config.cvec_gate_explicit || (!config.cvec_gate.empty() && config.cvec_gate != "think"))
        add("CVEC_GATE", config.cvec_gate);
    if (config.cvec_deadline_explicit || config.cvec_deadline != 0)
        add("CVEC_DEADLINE", std::to_string(config.cvec_deadline));
    if (!config.lora_adapters.empty()) {
        std::string joined, scale_flags;
        bool emit_scale_flags = false;
        for (const LoraSpec& item : config.lora_adapters) {
            if (!joined.empty()) joined += ';', scale_flags += ';';
            joined += item.path + ":" + detail::format_float(item.scale);
            scale_flags += item.scale_explicit ? '1' : '0';
            if (item.scale_explicit && item.scale == 1.0f) emit_scale_flags = true;
        }
        add("LORA", std::move(joined));
        if (emit_scale_flags) add("LORA_SCALE_FLAG", std::move(scale_flags));
    }
    if (config.specdec_kind != SpecDecKind::Auto) add("SPECDEC", std::string(to_string(config.specdec_kind)));
    if (!config.router_plugin_spec.empty()) add("ROUTER_PLUGIN", config.router_plugin_spec);
    if (!config.looped_adapter_path.empty()) add("LOOPED_ADAPTER", config.looped_adapter_path);
    if (config.max_context > 0) add("MAX_CONTEXT", std::to_string(config.max_context));
    std::string disabled;
    const auto off = [&](bool enabled, std::string_view name) {
        if (enabled) return;
        if (!disabled.empty()) disabled += ',';
        disabled += name;
    };
    off(config.defaults.vision, "vision");
    off(config.defaults.prompt_cache, "prompt-cache");
    off(config.defaults.tools, "tools");
    off(config.defaults.thinking, "thinking");
    if (!disabled.empty()) add("DISABLE", std::move(disabled));
    return vars;
}

std::string_view unified_flags_help() noexcept {
    return "Modular engine options (every model family, direct runs and --serve):\n"
           "  --parallel tp|ep|hybrid      how several GPUs share the model (TUNDRA_PARALLEL);\n"
           "                               by default it follows --tp and --ep\n"
           "  --tp 1|2|4                   tensor parallel degree (TUNDRA_TP, default 1)\n"
           "  --ep 1|2|4                   expert parallel degree (TUNDRA_EP, default 1)\n"
           "  --offload vram|ram|nvme      where experts live beyond VRAM (TUNDRA_OFFLOAD, default vram)\n"
           "  --expert-predictor FILE.gguf a trained predictor that prefetches experts (TUNDRA_EXPERT_PREDICTOR)\n"
           "  --cvec FILE.gguf[:SCALE]     a control vector, repeatable (TUNDRA_CVEC, ';' between entries);\n"
           "                               a negative scale steers away from the direction\n"
           "  --cvec-scale SCALE           the scale of the --cvec before it\n"
           "  --cvec-layers FIRST:LAST     the layers of the --cvec before it (TUNDRA_CVEC_LAYERS)\n"
           "  --cvec-start N               reasoning token offset to activate additive --cvec (TUNDRA_CVEC_START, default 1024)\n"
           "  --cvec-gate think|always     conditional reasoning gate for additive --cvec (TUNDRA_CVEC_GATE, default think)\n"
           "  --cvec-deadline N            hardened deadline exit threshold in remaining tokens (TUNDRA_CVEC_DEADLINE, default 0)\n"
           "  --lora FILE.gguf[:SCALE]     a GGUF LoRA adapter, repeatable (TUNDRA_LORA, ';' between entries)\n"
           "  --specdec auto|dflash2|dfly|dspark|mtp|off\n"
           "                               speculative decoding (TUNDRA_SPECDEC, default auto)\n"
           "  --router-plugin NAME[:ARG]   a custom expert router hook (TUNDRA_ROUTER_PLUGIN)\n"
           "  --looped-adapter FILE.gguf   a recurrent depth-looping adapter (TUNDRA_LOOPED_ADAPTER)\n"
           "  --max-context N              the context in tokens (TUNDRA_MAX_CONTEXT); --context N is the\n"
           "                               same; 0 or not given: the model's own default\n"
           "  --no-vision --no-prompt-cache --no-tools --no-thinking\n"
           "                               switch off what is on by default when the model supports it\n"
           "                               (TUNDRA_DISABLE=vision,prompt-cache,tools,thinking)\n";
}

} // namespace tundra::core
