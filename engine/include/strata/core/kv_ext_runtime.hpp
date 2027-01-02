// SPDX-License-Identifier: MIT
#pragma once
#include "strata/core/kv_ext.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include <memory>

namespace strata::core {
struct QsaExtState {
    int device = 0;
    KvExtConfig config;
    int64_t capacity = 0, committed_tokens = 0, committed_groups = 0;
    int64_t end = 0, ring_head = 0, ring_cap = 0;
    uint16_t* ring = nullptr; // [K,V][token][head][channel]
    uint8_t *keys = nullptr, *values = nullptr;
    bool owns_tiles = false;
    QsaExtState() = default;
    QsaExtState(const QsaExtState&) = delete;
    ~QsaExtState();
};

inline KvExtConfig qsa_ext_config;
std::shared_ptr<QsaExtState> kv_ext_create(KvExtConfig, int64_t capacity, int draft, bool external_tiles=false);
void kv_ext_reset(QsaExtState&);
bool kv_ext_append_steps(QsaExtState&, const float*, const float*, const int*, int, void*);
bool kv_ext_append(QsaExtState&, const float*, const float*, int n, void*);
bool kv_ext_commit(QsaExtState&, int64_t end, void*);
bool qsa_ext_decode(const float*, kernels::QsaAttnPools, const int*, const int*,
                    int cap, int page, float* scratch, float* out, int n, void*,
                    const int* committed_step = nullptr);
bool qsa_ext_prompt(const float*, const float*, const float*, kernels::QsaAttnPools,
                    const int*, const int*, int cap, int page, float*, float*,
                    int64_t start, int n, int batch, void*);
}
