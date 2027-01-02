// SPDX-License-Identifier: MIT
#pragma once

#if defined(STRATA_KVARN_ALL_PAIRS) && STRATA_KVARN_ALL_PAIRS
#undef STRATA_KVARN_PAIR_SET_ID
#define STRATA_KVARN_PAIR_SET_ID 2
#elif defined(STRATA_KVARN_K_GE_V) && STRATA_KVARN_K_GE_V
#undef STRATA_KVARN_PAIR_SET_ID
#define STRATA_KVARN_PAIR_SET_ID 1
#elif !defined(STRATA_KVARN_PAIR_SET_ID)
#define STRATA_KVARN_PAIR_SET_ID 0
#endif

namespace strata::core {

static_assert(STRATA_KVARN_PAIR_SET_ID >= 0 && STRATA_KVARN_PAIR_SET_ID <= 2);

constexpr const char* kv_ext_kvarn_pair_set_name() noexcept {
    return STRATA_KVARN_PAIR_SET_ID == 0 ? "default" :
           STRATA_KVARN_PAIR_SET_ID == 1 ? "k_ge_v" : "all";
}

constexpr bool kv_ext_kvarn_pair_in_set(int set, int k, int v) noexcept {
    if (k < 2 || k > 8 || v < 2 || v > 8) return false;
    if (set == 2) return true;
    if (set == 1) return k >= v;
    return set == 0 && (k == v || (k <= 7 && k == v + 1) || k == v + 2);
}

constexpr bool kv_ext_kvarn_pair_compiled(int k, int v) noexcept {
    return kv_ext_kvarn_pair_in_set(STRATA_KVARN_PAIR_SET_ID, k, v);
}

}  // namespace strata::core
