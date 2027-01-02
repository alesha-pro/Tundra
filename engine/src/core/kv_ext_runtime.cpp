// SPDX-License-Identifier: MIT
#include "strata/core/kv_ext_runtime.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/kv_kvarn.hpp"

namespace strata::core {
bool QsaState::is_kvarn_codec() const {
#ifdef STRATA_QSA_EXT
    return ext && ext->config.is_kvarn_codec();
#else
    return false;
#endif
}

void kv_ext_reset(QsaExtState& s) {
    const OnDevice on(s.device);
    s.committed_groups = s.committed_tokens = s.end = s.ring_head = 0;
}

QsaExtState::~QsaExtState() {
    const OnDevice on(device);
    cudaFree(ring);
    if (owns_tiles) {
        cudaFree(keys);
        cudaFree(values);
    }
}

std::shared_ptr<QsaExtState> kv_ext_create(KvExtConfig c, int64_t capacity, int draft, bool external_tiles) {
    if (!c.is_extended_kv() || c.pt_tokens < 0 || c.pt_tokens > INT32_MAX ||
        draft < 0 || capacity <= 0 || capacity > INT32_MAX) return {};
    auto s = std::make_shared<QsaExtState>();
    if (cudaGetDevice(&s->device) != cudaSuccess) return {};
    s->config = c;
    s->capacity = capacity;
    s->ring_cap = (c.pt_tokens + draft + (c.is_kvarn_codec() ? 127 : 0) + 127) / 128 * 128;
    const size_t bytes = s->ring_cap * 1024 * sizeof(uint16_t);
    if (cudaMalloc(&s->ring, bytes) != cudaSuccess || cudaMemset(s->ring, 0, bytes) != cudaSuccess) return {};
    if (c.is_kvarn_codec()) {
        s->owns_tiles=!external_tiles;
        const size_t slices = capacity / 128 * 4;
        if (!kv_ext_kvarn_pair_compiled(c.k_bits, c.v_bits) ||
            (s->owns_tiles && slices && (cudaMalloc(&s->keys, slices*kvarn_slice_bytes(c.k_bits)) != cudaSuccess ||
                        cudaMalloc(&s->values, slices*kvarn_slice_bytes(c.v_bits)) != cudaSuccess))) return {};
    }
    return s;
}
}
