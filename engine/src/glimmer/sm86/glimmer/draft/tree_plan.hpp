#pragma once
#include <cmath>
#include <cstdint>

namespace glimmer::draft {
constexpr int MAX_TREE_N = 32;

struct TreePlan {
    int count;                      // active tree width N (16..32)
    int ids[MAX_TREE_N];            // node token IDs; ids[0] == state->anchor
    int8_t parent[MAX_TREE_N];      // parent node index in [0..N-1], parent[0] == -1
    int8_t depth[MAX_TREE_N];       // depth from root in [0..15], depth[0] == 0
    uint32_t anc_mask[MAX_TREE_N];  // bit j set iff node j is an ancestor of or equal to node u
};
static_assert(sizeof(TreePlan) == 324);

// Deterministic host reference for pair-scored tree selection (canonical depth-major order).
// Tie-break: maximize cumulative logp, then minimize (depth, parent_order_in_depth, cand_slot).
inline void build_pastree_host(
    int anchor_id,
    const int* cand_ids,   // [15 * 16]
    const float* logp,     // [15 * 16 * 16] row-wise log_softmax
    int tree_n,
    TreePlan* plan) {
    if (tree_n < 1) tree_n = 1;
    if (tree_n > MAX_TREE_N) tree_n = MAX_TREE_N;

    int8_t sorted_slot[MAX_TREE_N][16];
    float sorted_lp[MAX_TREE_N][16];
    int8_t next_rank[MAX_TREE_N];
    double node_score[MAX_TREE_N];
    int8_t node_slot[MAX_TREE_N];
    int raw_id[MAX_TREE_N];
    int8_t raw_parent[MAX_TREE_N];
    int8_t raw_depth[MAX_TREE_N];

    raw_id[0] = anchor_id;
    raw_parent[0] = -1;
    raw_depth[0] = 0;
    node_score[0] = 0.0;
    node_slot[0] = 0;

    auto init_children = [&](int u) {
        int d = int(raw_depth[u]);
        if (d >= 15) {
            next_rank[u] = 16;
            return;
        }
        const float* row = logp + d * 256 + (d == 0 ? 0 : int(node_slot[u]) * 16);
        int8_t idx[16];
        float val[16];
        for (int j = 0; j < 16; ++j) {
            idx[j] = static_cast<int8_t>(j);
            float v = row[j];
            val[j] = std::isfinite(v) ? v : -1e30f;
        }
        for (int i = 1; i < 16; ++i) {
            float kv = val[i];
            int8_t ki = idx[i];
            int j = i - 1;
            while (j >= 0 && (val[j] < kv || (val[j] == kv && idx[j] > ki))) {
                val[j + 1] = val[j];
                idx[j + 1] = idx[j];
                --j;
            }
            val[j + 1] = kv;
            idx[j + 1] = ki;
        }
        for (int j = 0; j < 16; ++j) {
            sorted_slot[u][j] = idx[j];
            sorted_lp[u][j] = val[j];
        }
        next_rank[u] = 0;
    };

    init_children(0);

    int actual_n = 1;
    for (int cur_n = 1; cur_n < tree_n; ++cur_n) {
        int best_p = -1;
        double best_sc = -1e300;
        int best_d = 99;
        int best_slot = 99;
        for (int p = 0; p < cur_n; ++p) {
            int rk = int(next_rank[p]);
            if (rk >= 16) continue;
            double sc = node_score[p] + double(sorted_lp[p][rk]);
            int nd = int(raw_depth[p]) + 1;
            int ns = int(sorted_slot[p][rk]);
            bool better = (best_p < 0) || (sc > best_sc) ||
                          (sc == best_sc && (nd < best_d ||
                                             (nd == best_d && (p < best_p ||
                                                               (p == best_p && ns < best_slot)))));
            if (better) {
                best_p = p;
                best_sc = sc;
                best_d = nd;
                best_slot = ns;
            }
        }
        if (best_p < 0) break;
        next_rank[best_p]++;
        raw_id[cur_n] = cand_ids[(best_d - 1) * 16 + best_slot];
        raw_parent[cur_n] = static_cast<int8_t>(best_p);
        raw_depth[cur_n] = static_cast<int8_t>(best_d);
        node_score[cur_n] = best_sc;
        node_slot[cur_n] = static_cast<int8_t>(best_slot);
        init_children(cur_n);
        actual_n = cur_n + 1;
    }

    int8_t old_to_new[MAX_TREE_N];
    int out_idx = 0;
    for (int d = 0; d <= 15; ++d) {
        for (int u = 0; u < actual_n; ++u) {
            if (int(raw_depth[u]) == d) {
                old_to_new[u] = static_cast<int8_t>(out_idx);
                plan->ids[out_idx] = raw_id[u];
                plan->depth[out_idx] = static_cast<int8_t>(d);
                int8_t op = raw_parent[u];
                int8_t np = (op < 0) ? int8_t(-1) : old_to_new[op];
                plan->parent[out_idx] = np;
                plan->anc_mask[out_idx] = (np < 0) ? 1u : (plan->anc_mask[np] | (1u << out_idx));
                ++out_idx;
            }
        }
    }
    plan->count = actual_n;
    for (int u = actual_n; u < MAX_TREE_N; ++u) {
        plan->ids[u] = 0;
        plan->parent[u] = -1;
        plan->depth[u] = 0;
        plan->anc_mask[u] = 0u;
    }
}
} // namespace glimmer::draft
