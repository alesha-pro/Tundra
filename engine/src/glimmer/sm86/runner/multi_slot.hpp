// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#pragma once

#include "glimmer/weights/weights.hpp"
#include "kv_policy.hpp"
#include "session.hpp"

namespace glimmer {

// Multi-slot continuous batching stdio server (--serve-stdio --parallel N) for
// tiled GGUF Muse-Glimmer 1.5 checkpoints across 1, 2, or 3 GPUs.
// Uses PagedKvPool (512-token global pages with refcounted prefix-cache sharing
// + per-slot 39-layer local SWA rings) and position-anchored seg_tiles(global, pos)
// so concurrent batched requests stay bit-identical to single-slot runs.
int run_multi_slot_stdio(int devices, const std::vector<int>& explicit_gpu_ids,
                         int parallel_slots, int capacity,
                         bool reuse_default, bool vision_enabled,
                         bool fast_prefill, KvChoice active_kv,
                         const Weights& wt, const Control& control,
                         const std::vector<tundra::core::LoraAdapter>& loaded_loras = {},
                         size_t vram_budget_bytes = 0);

} // namespace glimmer
