// The unified command line and environment of the modular engine. One grammar for
// every model family, for a direct run and for --serve alike:
//
//   --parallel <tp|ep|hybrid>             TUNDRA_PARALLEL
//   --tp <1|2|4>                          TUNDRA_TP             (STRATA_TP)
//   --ep <1|2|4>                          TUNDRA_EP             (STRATA_EP)
//   --offload <vram|ram|nvme>             TUNDRA_OFFLOAD
//   --expert-predictor <path.gguf>        TUNDRA_EXPERT_PREDICTOR
//   --cvec <path.gguf[:scale]>            TUNDRA_CVEC           (repeatable; ';' between entries)
//   --lora <path.gguf[:scale]>            TUNDRA_LORA           (repeatable; ';' between entries)
//   --specdec <auto|dflash2|dfly|dspark|mtp|off>   TUNDRA_SPECDEC
//   --router-plugin <name[:arg]>          TUNDRA_ROUTER_PLUGIN
//   --looped-adapter <path.gguf>          TUNDRA_LOOPED_ADAPTER
//   --max-context <N>                     TUNDRA_MAX_CONTEXT    (--context <N> is the same; 0: the model's default)
//   --no-vision --no-prompt-cache --no-tools --no-thinking
//                                         TUNDRA_DISABLE=vision,prompt-cache,tools,thinking
//
// A flag on the command line wins over TUNDRA_<NAME>, which wins over the older
// STRATA_<NAME>. Every flag also reads as --flag=value.
//
// Kept working from before:
//   --parallel <N>            a number is the family's own request count: left alone
//   --cvec FILE --cvec-scale S --cvec-layers FIRST:LAST   (or "--cvec-layers FIRST LAST")
//   --cvec-layers also travels as TUNDRA_CVEC_LAYERS: one FIRST:LAST for each --cvec, ';' between them
//   --expert-profile FILE     recorded as the read-only expert profile, and left in place
//   --max-context N, --context N   recorded as max_context, and left in place: each engine
//                             takes its context under its own flag
#pragma once
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tundra/core/execution_config.hpp"

namespace tundra::core {

std::string_view to_string(ParallelMode mode) noexcept;   // "single", "tp", "ep", "hybrid"
std::string_view to_string(OffloadTier tier) noexcept;    // "vram", "ram", "nvme"
std::string_view to_string(SpecDecKind kind) noexcept;    // "auto", "off", "dflash2", "dfly", "dspark", "mtp"

// Case does not matter. --parallel has no "single": one GPU is the absence of the flag.
std::optional<ParallelMode> parse_parallel_mode(std::string_view text) noexcept;
std::optional<OffloadTier> parse_offload_tier(std::string_view text) noexcept;
std::optional<SpecDecKind> parse_specdec_kind(std::string_view text) noexcept;

constexpr bool is_valid_parallel_degree(int degree) noexcept { return degree == 1 || degree == 2 || degree == 4; }

// "path.gguf" or "path.gguf:scale". The scale is any finite number: a negative one
// steers away from the direction.
// A Windows drive letter ("C:\vec.gguf") is part of the path.
bool parse_control_vec(std::string_view text, ControlVecSpec& out, std::string& error);

// "path.gguf" or "path.gguf:scale". Any finite float32 scale; 0 disables runtime apply.
// A Windows drive letter ("C:\adapter.gguf") is part of the path.
bool parse_lora_spec(std::string_view text, LoraSpec& out, std::string& error);

// How the parser reads a variable. Empty optional: the variable is not set.
using EnvLookup = std::function<std::optional<std::string>(std::string_view name)>;

// The process environment.
EnvLookup process_environment();

struct ParseOptions {
    bool check_files = true;        // a named file must exist (off for a dry run or a plan)
    bool read_environment = true;   // off: the command line only
};

struct ParseResult {
    ExecutionConfig config;
    // What the core did not take, in order: family flags, --serve, positionals, the
    // family's own "--parallel N". Every unified flag is gone from this list, so a
    // runner that still reads --tp or --cvec itself must take them from `config`.
    // Two are recorded and also left here: --expert-profile and --max-context / --context.
    std::vector<std::string> passthrough;
    std::vector<std::string> errors;      // empty: the config can be used
    std::vector<std::string> warnings;
    bool parallel_mode_explicit = false;  // --parallel or TUNDRA_PARALLEL named the mode
    bool ok() const noexcept { return errors.empty(); }
};

// `args` are the arguments after the program name.
ParseResult parse_cli(std::span<const std::string_view> args, const EnvLookup& env, const ParseOptions& options = {});

// argv as main() gets it (argv[0] is skipped), with the process environment.
ParseResult parse_cli(int argc, const char* const* argv, const ParseOptions& options = {});

// What is wrong with a config whichever model runs it: degrees outside 1, 2, 4, a
// mode that contradicts them, a negative scale, an empty or missing file, an expert
// profile that would be written over. `expert_profile_save_path` is the family's own
// --expert-profile-save target, when it has one.
std::vector<std::string> validate(const ExecutionConfig& config, bool check_files = true,
                                  std::string_view expert_profile_save_path = {});

// True when `path` names the user's expert profile: a file the engine reads and
// never writes. Ask before any write that takes its target from the user.
bool is_expert_profile(const ExecutionConfig& config, std::string_view path);

// The config as unified flags, and as TUNDRA_* variables. Both name only what
// differs from the defaults, and parse_cli reads them back to the same config.
// The variables carry no layer range of a control vector and no expert profile:
// those are command line settings.
std::vector<std::string> to_argv(const ExecutionConfig& config);
std::vector<std::pair<std::string, std::string>> to_environment(const ExecutionConfig& config);

// The help text of the unified flags, for a runner's --help.
std::string_view unified_flags_help() noexcept;

} // namespace tundra::core
