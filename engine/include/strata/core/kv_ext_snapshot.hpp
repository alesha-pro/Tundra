// SPDX-License-Identifier: MIT
#pragma once
#include "strata/core/kv_ext_runtime.hpp"
#include <vector>

namespace strata::core {
struct KvExtHeader {
    uint32_t version, flags, codec, k_bits, v_bits, iters;
    int64_t tail, tokens, groups, ring_cap, ring_head;
};
size_t kv_ext_snapshot_bytes(const QsaExtState&, int64_t);
bool kv_ext_save(const QsaExtState&, int64_t, std::vector<uint8_t>&, std::string&);
bool kv_ext_restore(QsaExtState&, int64_t, const std::vector<uint8_t>&, std::string&, bool validate_only=false);
}
