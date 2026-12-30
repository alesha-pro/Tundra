// Tundra v2 core contract: the execution settings every model family shares.
// The types below are the Wave 1 ABI: no member is removed, renamed or moved.
// Wave 3 appended ExecutionConfig::max_context after the last Wave 1 member.
// Add helpers in the sibling headers. Including this header or model_adapter.hpp
// gives the whole contract: each one pulls in the other.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tundra::parallel { class ParallelismEngine; }
namespace tundra::experts  { class TieredExpertStore; }
namespace tundra::plugins  { class HookChain; }

namespace tundra::core {

enum class ParallelMode : uint8_t { Single = 0, TP = 1, EP = 2, Hybrid = 3 };
enum class OffloadTier  : uint8_t { VRAM = 0, RAM = 1, NVMe = 2 };
enum class SpecDecKind  : uint8_t { Auto = 0, Off = 1, DFlash2 = 2, DFly = 3, DSpark = 4, MTP = 5 };

struct ControlVecSpec {
    std::string path;
    float scale = 1.0f;
    int layer_begin = 0;
    int layer_end = -1;
    bool scale_explicit = false;
};

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
    bool scale_explicit = false;
};

struct CapabilityDefaults {
    bool vision = true;
    bool prompt_cache = true;
    bool tools = true;
    bool thinking = true;
};

struct ExecutionConfig {
    std::string model_path;
    std::string vision_path;       // auto-discovered if empty & model supports vision
    std::string drafter_path;      // optional external drafter GGUF
    std::string expert_profile_path; // strictly read-only! never mutate user file on exit
    ParallelMode parallel_mode = ParallelMode::Single;
    int tp_degree = 1;
    int ep_degree = 1;
    std::vector<int> device_ids;
    OffloadTier offload_tier = OffloadTier::VRAM;
    std::size_t vram_hot_slots = 0;     // 0 = auto-fit
    std::size_t vram_live_ring_slots = 0;
    int cpu_lane_threads = 0;           // 0 = auto physical cores
    bool nvme_direct_io = true;
    SpecDecKind specdec_kind = SpecDecKind::Auto;
    int specdec_max_draft = 0;          // 0 = adaptive / model default
    std::string expert_predictor_path;
    std::vector<ControlVecSpec> control_vectors;
    std::string router_plugin_spec;
    std::string looped_adapter_path;
    CapabilityDefaults defaults{};
    int max_context = 0;                // tokens of context; 0 = the model's or the adapter's default
    int cvec_start = 1024;              // reasoning token index to activate additive cvec (default 1024)
    std::string cvec_gate = "think";    // think | always (default think)
    int cvec_deadline = 0;              // optional hardened deadline exit remaining-token threshold (0 = off)
    bool cvec_start_explicit = false;
    bool cvec_gate_explicit = false;
    bool cvec_deadline_explicit = false;
    std::vector<LoraSpec> lora_adapters;
    std::string fitq_path;              // opt-in --fitq PATH (FITQ 2.0 checkpoint dir or fitq_manifest.json)
};

struct ModelCapabilities {
    std::string_view family_id;     // "hy41", "qwen4", "glimmer", "nano", "inkling", "dsv41"
    bool supports_tp = true;
    bool supports_ep = true;
    bool supports_hybrid_parallel = true;
    bool is_moe = true;
    bool supports_vision = false;
    bool supports_prompt_cache = true;
    bool supports_tools = true;
    bool supports_thinking = true;
    SpecDecKind native_specdec = SpecDecKind::Off;
};

struct RuntimeContext {
    const ExecutionConfig* config = nullptr;
    parallel::ParallelismEngine* parallel = nullptr;
    experts::TieredExpertStore* expert_store = nullptr;
    plugins::HookChain* hooks = nullptr;
};

} // namespace tundra::core

#include "tundra/core/model_adapter.hpp"
