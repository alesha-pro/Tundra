#include "glimmer/draft/dflash_engine.hpp"
#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/kernels/attn_prep.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace glimmer;
namespace d = glimmer::draft;
namespace t = glimmer::target;
using d::B;

void ck(cudaError_t rc, int line) {
    if (rc != cudaSuccess)
        throw std::runtime_error("CUDA error at line " + std::to_string(line) + ": " + cudaGetErrorString(rc));
}
#define CU(x) ck((x), __LINE__)

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void log_softmax_host(const float* lattice, float* logp) {
    for (int r = 0; r < 15; ++r) {
        for (int p = 0; p < 16; ++p) {
            const float* src = lattice + r * 256 + p * 16;
            float* dst = logp + r * 256 + p * 16;
            float mx = src[0];
            for (int j = 1; j < 16; ++j) if (src[j] > mx) mx = src[j];
            float sum = 0.0f;
            for (int j = 0; j < 16; ++j) sum += std::exp(src[j] - mx);
            float lsum = std::log(sum);
            for (int j = 0; j < 16; ++j) dst[j] = (src[j] - mx) - lsum;
        }
    }
}

void test_gpu_selector_and_timing() {
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    d::State *d_state = nullptr;
    d::Candidate *d_cands = nullptr;
    float *d_lattice = nullptr, *d_logp = nullptr;
    d::TreePlan *d_plan = nullptr;
    CU(cudaMalloc(&d_state, sizeof(d::State)));
    CU(cudaMalloc(&d_cands, sizeof(d::Candidate) * 15 * 16));
    CU(cudaMalloc(&d_lattice, sizeof(float) * 15 * 16 * 16));
    CU(cudaMalloc(&d_logp, sizeof(float) * 15 * 16 * 16));
    CU(cudaMalloc(&d_plan, sizeof(d::TreePlan)));

    std::vector<d::Candidate> h_cands(15 * 16);
    std::vector<int> h_cand_ids(15 * 16);
    std::vector<float> h_lattice(15 * 16 * 16), h_logp(15 * 16 * 16);

    for (int tc = 0; tc < 120; ++tc) {
        const int tree_n = (tc % 5 == 0) ? 32 : 16;
        d::State h_state{100 + tc, 0, 0, 64, 0, 0};
        for (int r = 0; r < 15; ++r) {
            for (int j = 0; j < 16; ++j) {
                int id = 1000 + r * 32 + j;
                h_cands[r * 16 + j] = {0.f, id};
                h_cand_ids[r * 16 + j] = id;
            }
        }
        if (tc == 0) {
            std::fill(h_lattice.begin(), h_lattice.end(), 0.0f);
        } else if (tc == 1) {
            std::fill(h_lattice.begin(), h_lattice.end(), -25.0f);
            for (int r = 0; r < 15; ++r) h_lattice[r * 256 + (r == 0 ? 0 : (r - 1)) * 16 + r] = 15.0f;
        } else {
            for (float& v : h_lattice) v = dist(rng);
        }

        CU(cudaMemcpy(d_state, &h_state, sizeof(h_state), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_cands, h_cands.data(), sizeof(d::Candidate) * 15 * 16, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_lattice, h_lattice.data(), sizeof(float) * 15 * 16 * 16, cudaMemcpyHostToDevice));

        d::build_pastree(d_state, d_cands, d_lattice, d_logp, d_plan, tree_n, 0);
        CU(cudaDeviceSynchronize());

        d::TreePlan gpu_plan{}, cpu_plan{};
        CU(cudaMemcpy(&gpu_plan, d_plan, sizeof(gpu_plan), cudaMemcpyDeviceToHost));
        log_softmax_host(h_lattice.data(), h_logp.data());
        d::build_pastree_host(h_state.anchor, h_cand_ids.data(), h_logp.data(), tree_n, &cpu_plan);

        require(std::memcmp(&gpu_plan, &cpu_plan, sizeof(d::TreePlan)) == 0,
                "GPU build_pastree diverged from host reference on case " + std::to_string(tc));
    }

    // Measure GPU selector latency (log_softmax_lattice + choose_pastree).
    cudaEvent_t e0{}, e1{};
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    for (int i = 0; i < 20; ++i)
        d::build_pastree(d_state, d_cands, d_lattice, d_logp, d_plan, 16, 0);
    CU(cudaDeviceSynchronize());
    CU(cudaEventRecord(e0, 0));
    constexpr int iters = 200;
    for (int i = 0; i < iters; ++i)
        d::build_pastree(d_state, d_cands, d_lattice, d_logp, d_plan, 16, 0);
    CU(cudaEventRecord(e1, 0));
    CU(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CU(cudaEventElapsedTime(&ms, e0, e1));
    std::cout << "selector_pastree16_us=" << (ms * 1000.0f / iters) << "\n";

    CU(cudaEventDestroy(e0));
    CU(cudaEventDestroy(e1));
    CU(cudaFree(d_state));
    CU(cudaFree(d_cands));
    CU(cudaFree(d_lattice));
    CU(cudaFree(d_logp));
    CU(cudaFree(d_plan));
}

void test_commit_tree_kernel() {
    // Construct a branching N=16 tree:
    // 0 (root, d=0) -> 1 (d=1, id=11), 2 (d=1, id=12)
    // 1 -> 3 (d=2, id=21), 4 (d=2, id=22)
    // 2 -> 5 (d=2, id=25), 6 (d=2, id=26)
    // 5 -> 7 (d=3, id=35)
    // 7 -> 8 (d=4, id=45) -> ... -> 15
    d::TreePlan h_plan{};
    h_plan.count = 16;
    const int8_t parents[16] = {-1, 0, 0, 1, 1, 2, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14};
    const int ids[16]        = {10, 11, 12, 21, 22, 25, 26, 35, 45, 55, 65, 75, 85, 95, 105, 115};
    for (int u = 0; u < 16; ++u) {
        h_plan.ids[u] = ids[u];
        h_plan.parent[u] = parents[u];
        h_plan.depth[u] = (u == 0) ? 0 : static_cast<int8_t>(h_plan.depth[parents[u]] + 1);
        h_plan.anc_mask[u] = (u == 0) ? 1u : (h_plan.anc_mask[parents[u]] | (1u << u));
    }

    d::State *d_state = nullptr;
    d::TreePlan *d_plan = nullptr;
    int *d_target = nullptr;
    d::RoundOutput *d_out = nullptr;
    CU(cudaMalloc(&d_state, sizeof(d::State)));
    CU(cudaMalloc(&d_plan, sizeof(d::TreePlan)));
    CU(cudaMalloc(&d_target, sizeof(int) * 16));
    CU(cudaMalloc(&d_out, sizeof(d::RoundOutput)));
    CU(cudaMemcpy(d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

    // Case A: match non-contiguous branch 0 -> 2 -> 5 -> 7 -> bonus(999).
    {
        d::State st{10, 100, 0, 32, 0, 0};
        int tgt[16]{};
        tgt[0] = 12;   // matches child 2
        tgt[2] = 25;   // matches child 5
        tgt[5] = 35;   // matches child 7
        tgt[7] = 999;  // bonus (no child 999)
        CU(cudaMemcpy(d_state, &st, sizeof(st), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_target, tgt, sizeof(tgt), cudaMemcpyHostToDevice));
        d::commit_tree(d_state, d_plan, d_target, d_out, 0);
        CU(cudaDeviceSynchronize());
        d::State out_st{};
        d::RoundOutput out{};
        CU(cudaMemcpy(&out_st, d_state, sizeof(out_st), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(&out, d_out, sizeof(out), cudaMemcpyDeviceToHost));
        require(out.count == 4 && out_st.committed_count == 4 && out_st.commit_k == 3, "Case A count");
        require(out_st.pos == 104 && out_st.anchor == 999 && out_st.stopped == 0, "Case A state");
        const int exp_emit[4] = {12, 25, 35, 999};
        const int8_t exp_path[4] = {0, 2, 5, 7};
        for (int i = 0; i < 4; ++i) {
            require(out.emitted_ids[i] == exp_emit[i], "Case A emitted");
            require(out_st.path_indices[i] == exp_path[i], "Case A path_indices");
        }
    }

    // Case B: stop token 200001 on child 2 stops immediately with path [0, 2].
    {
        d::State st{10, 50, 0, 32, 0, 0};
        int tgt[16]{};
        tgt[0] = 12;
        tgt[2] = 200001;
        CU(cudaMemcpy(d_state, &st, sizeof(st), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_target, tgt, sizeof(tgt), cudaMemcpyHostToDevice));
        d::commit_tree(d_state, d_plan, d_target, d_out, 0);
        CU(cudaDeviceSynchronize());
        d::State out_st{};
        d::RoundOutput out{};
        CU(cudaMemcpy(&out_st, d_state, sizeof(out_st), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(&out, d_out, sizeof(out), cudaMemcpyDeviceToHost));
        require(out.count == 2 && out.stop_flag == 1 && out_st.stopped == 1, "Case B stop");
        require(out_st.path_indices[0] == 0 && out_st.path_indices[1] == 2, "Case B path");
    }

    // Case C: remaining budget == 2 cuts off even if child 5 would match.
    {
        d::State st{10, 50, 0, 2, 0, 0};
        int tgt[16]{};
        tgt[0] = 12;
        tgt[2] = 25;
        tgt[5] = 35;
        CU(cudaMemcpy(d_state, &st, sizeof(st), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_target, tgt, sizeof(tgt), cudaMemcpyHostToDevice));
        d::commit_tree(d_state, d_plan, d_target, d_out, 0);
        CU(cudaDeviceSynchronize());
        d::State out_st{};
        d::RoundOutput out{};
        CU(cudaMemcpy(&out_st, d_state, sizeof(out_st), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(&out, d_out, sizeof(out), cudaMemcpyDeviceToHost));
        require(out.count == 2 && out_st.remaining == 0 && out.stop_flag == 1, "Case C remaining");
        require(out_st.path_indices[0] == 0 && out_st.path_indices[1] == 2, "Case C path");
    }

    CU(cudaFree(d_state));
    CU(cudaFree(d_plan));
    CU(cudaFree(d_target));
    CU(cudaFree(d_out));
}

// Build a realistic branching TreePlan (N=16, max depth 6) for attention tests.
d::TreePlan make_branching_plan() {
    d::TreePlan plan{};
    plan.count = 16;
    const int8_t parents[16] = {-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 6, 8, 8, 10, 11, 14};
    for (int u = 0; u < 16; ++u) {
        plan.ids[u] = 100 + u;
        plan.parent[u] = parents[u];
        plan.depth[u] = (u == 0) ? 0 : static_cast<int8_t>(plan.depth[parents[u]] + 1);
        plan.anc_mask[u] = (u == 0) ? 1u : (plan.anc_mask[parents[u]] | (1u << u));
    }
    return plan;
}

std::vector<int> path_to_root(const d::TreePlan& plan, int node) {
    std::vector<int> path;
    for (int u = node; u >= 0; u = int(plan.parent[u])) path.push_back(u);
    std::reverse(path.begin(), path.end());
    return path;
}

void fill_bf16(std::vector<B>& dst, std::mt19937& rng, float scale = 0.5f) {
    std::normal_distribution<float> dist(0.0f, scale);
    for (B& x : dst) x = B(dist(rng));
}

void test_split8_tree_attention_and_commit(bool global, bool packed, int pos) {
    const int heads = 32;
    const int groups = 2;
    const int split = 256;
    const int cap = ((pos + 64 + 63) / 64) * 64;
    const int positions = global ? cap : t::ring8;
    const size_t n_blocks = size_t(positions / 32) * groups;
    const size_t blk_bytes = packed ? sizeof(t::KVPacked) : sizeof(t::KVBlock);

    std::mt19937 rng(uint32_t(pos * 131 + (global ? 17 : 3) + (packed ? 53 : 0)));
    const d::TreePlan plan = make_branching_plan();

    // Allocate committed KV (tree run + reference AR run) and shadow KV.
    void *kv_tree = nullptr, *kv_ref = nullptr, *shadow_kv = nullptr;
    CU(cudaMalloc(&kv_tree, n_blocks * blk_bytes));
    CU(cudaMalloc(&kv_ref, n_blocks * blk_bytes));
    CU(cudaMalloc(&shadow_kv, size_t(groups) * blk_bytes));
    CU(cudaMemset(kv_tree, 0, n_blocks * blk_bytes));
    CU(cudaMemset(kv_ref, 0, n_blocks * blk_bytes));
    CU(cudaMemset(shadow_kv, 0, size_t(groups) * blk_bytes));

    int *d_pos = nullptr, *d_err = nullptr, *d_cnt = nullptr;
    int8_t *d_path = nullptr;
    d::TreePlan *d_plan = nullptr;
    CU(cudaMalloc(&d_pos, sizeof(int)));
    CU(cudaMalloc(&d_err, sizeof(int)));
    CU(cudaMalloc(&d_cnt, sizeof(int)));
    CU(cudaMalloc(&d_path, 16));
    CU(cudaMalloc(&d_plan, sizeof(d::TreePlan)));
    CU(cudaMemset(d_err, 0, sizeof(int)));
    CU(cudaMemcpy(d_plan, &plan, sizeof(plan), cudaMemcpyHostToDevice));

    B *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr;
    B *d_out_tree = nullptr, *d_out_ref = nullptr;
    t::Mean *d_means = nullptr;
    const int max_rows = 64;
    CU(cudaMalloc(&d_q, sizeof(B) * max_rows * heads * 128));
    CU(cudaMalloc(&d_k, sizeof(B) * max_rows * groups * 128));
    CU(cudaMalloc(&d_v, sizeof(B) * max_rows * groups * 128));
    CU(cudaMalloc(&d_gate, sizeof(B) * max_rows * heads * 128));
    CU(cudaMalloc(&d_out_tree, sizeof(B) * 16 * heads * 128));
    CU(cudaMalloc(&d_out_ref, sizeof(B) * 16 * heads * 128));
    const int cells = 16 * heads * ((cap + split - 1) / split + 12);
    CU(cudaMalloc(&d_means, sizeof(t::Mean) * cells));

    // Populate committed prefix [0 .. pos - 1] in chunks of 64.
    std::vector<B> h_q(max_rows * heads * 128), h_k(max_rows * groups * 128),
                   h_v(max_rows * groups * 128), h_gate(max_rows * heads * 128);
    for (int p = 0; p < pos; p += max_rows) {
        int m = (std::min)(max_rows, pos - p);
        fill_bf16(h_q, rng); fill_bf16(h_k, rng); fill_bf16(h_v, rng); fill_bf16(h_gate, rng);
        CU(cudaMemcpy(d_pos, &p, sizeof(int), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_q, h_q.data(), sizeof(B) * m * heads * 128, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_k, h_k.data(), sizeof(B) * m * groups * 128, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_v, h_v.data(), sizeof(B) * m * groups * 128, cudaMemcpyHostToDevice));
        t::Attention a{kv_tree, d_pos, d_err, heads, cap, split, global, packed};
        t::attention8(a, m, d_q, d_k, d_v, d_gate, nullptr, d_means, cells, 0);
    }
    CU(cudaDeviceSynchronize());

    // Prepare 16 tree query/key/value/gate rows.
    std::vector<B> tq(16 * heads * 128), tk(16 * groups * 128), tv(16 * groups * 128), tg(16 * heads * 128);
    fill_bf16(tq, rng); fill_bf16(tk, rng); fill_bf16(tv, rng); fill_bf16(tg, rng);

    CU(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_q, tq.data(), sizeof(B) * tq.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_k, tk.data(), sizeof(B) * tk.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_v, tv.data(), sizeof(B) * tv.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_gate, tg.data(), sizeof(B) * tg.size(), cudaMemcpyHostToDevice));

    t::Attention a_tree{kv_tree, d_pos, d_err, heads, cap, split, global, packed, 0, shadow_kv, d_plan};
    t::attention8(a_tree, 16, d_q, d_k, d_v, d_gate, d_out_tree, d_means, cells, 0);
    CU(cudaDeviceSynchronize());

    std::vector<B> out_tree(16 * heads * 128);
    CU(cudaMemcpy(out_tree.data(), d_out_tree, sizeof(B) * out_tree.size(), cudaMemcpyDeviceToHost));

    // Compare EVERY tree node against sequential M=1 AR on its exact ancestor chain!
    float max_abs_diff = 0.0f;
    for (int leaf : {15, 13, 12, 9, 7, 5, 0}) {
        auto path = path_to_root(plan, leaf);
        CU(cudaMemcpy(kv_ref, kv_tree, n_blocks * blk_bytes, cudaMemcpyDeviceToDevice));
        for (size_t step = 0; step < path.size(); ++step) {
            int u = path[step];
            int cur_pos = pos + int(step);
            CU(cudaMemcpy(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_q, tq.data() + u * heads * 128, sizeof(B) * heads * 128, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_k, tk.data() + u * groups * 128, sizeof(B) * groups * 128, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_v, tv.data() + u * groups * 128, sizeof(B) * groups * 128, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_gate, tg.data() + u * heads * 128, sizeof(B) * heads * 128, cudaMemcpyHostToDevice));
            t::Attention a_ref{kv_ref, d_pos, d_err, heads, cap, split, global, packed};
            t::attention8(a_ref, 1, d_q, d_k, d_v, d_gate, d_out_ref, d_means, cells, 0);
            CU(cudaDeviceSynchronize());
            std::vector<B> ref_row(heads * 128);
            CU(cudaMemcpy(ref_row.data(), d_out_ref, sizeof(B) * ref_row.size(), cudaMemcpyDeviceToHost));
            for (int c = 0; c < heads * 128; ++c) {
                float diff = std::fabs(float(out_tree[u * heads * 128 + c]) - float(ref_row[c]));
                if (diff > max_abs_diff) max_abs_diff = diff;
            }
        }
        // For leaf 15 (longest non-contiguous path [0, 1, 4, 8, 11, 14, 15]), verify commit_tree_kv_split8 bit-exactness!
        if (leaf == 15) {
            void* h_dst_tbl[52];
            void* h_src_tbl[52];
            int target_layer = global ? 3 : 0;
            for (int l = 0; l < 52; ++l) { h_dst_tbl[l] = nullptr; h_src_tbl[l] = nullptr; }
            // Reuse kv_tree/shadow_kv only on the tested layer; point other layers at matching dummy blocks.
            void *dummy_kv = nullptr, *dummy_sh = nullptr;
            CU(cudaMalloc(&dummy_kv, n_blocks * blk_bytes));
            CU(cudaMalloc(&dummy_sh, size_t(groups) * blk_bytes));
            CU(cudaMemset(dummy_kv, 0, n_blocks * blk_bytes));
            CU(cudaMemset(dummy_sh, 0, size_t(groups) * blk_bytes));
            void *dummy_kv_other = nullptr, *dummy_sh_other = nullptr;
            const size_t other_blocks = size_t((global ? t::ring8 : cap) / 32) * groups;
            const size_t other_blk_bytes = sizeof(t::KVBlock);
            CU(cudaMalloc(&dummy_kv_other, other_blocks * other_blk_bytes));
            CU(cudaMalloc(&dummy_sh_other, size_t(groups) * other_blk_bytes));
            CU(cudaMemset(dummy_kv_other, 0, other_blocks * other_blk_bytes));
            CU(cudaMemset(dummy_sh_other, 0, size_t(groups) * other_blk_bytes));
            for (int l = 0; l < 52; ++l) {
                bool lg = (l % 4 == 3);
                if (l == target_layer) {
                    h_dst_tbl[l] = kv_tree;
                    h_src_tbl[l] = shadow_kv;
                } else if (lg == global) {
                    h_dst_tbl[l] = dummy_kv;
                    h_src_tbl[l] = dummy_sh;
                } else {
                    h_dst_tbl[l] = dummy_kv_other;
                    h_src_tbl[l] = dummy_sh_other;
                }
            }
            void **d_dst_tbl = nullptr, **d_src_tbl = nullptr;
            CU(cudaMalloc(&d_dst_tbl, sizeof(h_dst_tbl)));
            CU(cudaMalloc(&d_src_tbl, sizeof(h_src_tbl)));
            CU(cudaMemcpy(d_dst_tbl, h_dst_tbl, sizeof(h_dst_tbl), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_src_tbl, h_src_tbl, sizeof(h_src_tbl), cudaMemcpyHostToDevice));

            int cnt = int(path.size());
            std::vector<int8_t> h_path(16, 0);
            for (int i = 0; i < cnt; ++i) h_path[i] = static_cast<int8_t>(path[i]);
            CU(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_cnt, &cnt, sizeof(int), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_path, h_path.data(), 16, cudaMemcpyHostToDevice));

            t::commit_tree_kv_split8(d_dst_tbl, d_src_tbl, d_pos, d_err, d_cnt, d_path, groups, packed, 0);
            CU(cudaDeviceSynchronize());

            if (global && packed && pos == 249) {
                cudaEvent_t ev0, ev1;
                CU(cudaEventCreate(&ev0));
                CU(cudaEventCreate(&ev1));
                for (int w = 0; w < 20; ++w)
                    t::commit_tree_kv_split8(d_dst_tbl, d_src_tbl, d_pos, d_err, d_cnt, d_path, groups, packed, 0);
                CU(cudaEventRecord(ev0, 0));
                for (int it = 0; it < 200; ++it)
                    t::commit_tree_kv_split8(d_dst_tbl, d_src_tbl, d_pos, d_err, d_cnt, d_path, groups, packed, 0);
                CU(cudaEventRecord(ev1, 0));
                CU(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CU(cudaEventElapsedTime(&ms, ev0, ev1));
                std::cout << "commit_tree_kv_split8_us=" << (ms * 1000.0f / 200.0f) << "\n";
                CU(cudaEventDestroy(ev0));
                CU(cudaEventDestroy(ev1));
            }

            std::vector<uint8_t> h_kv_tree(n_blocks * blk_bytes), h_kv_ref(n_blocks * blk_bytes);
            CU(cudaMemcpy(h_kv_tree.data(), kv_tree, h_kv_tree.size(), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(h_kv_ref.data(), kv_ref, h_kv_ref.size(), cudaMemcpyDeviceToHost));
            require(std::memcmp(h_kv_tree.data(), h_kv_ref.data(), h_kv_tree.size()) == 0,
                    "commit_tree_kv_split8 KV cache bytes differ from M=1 AR at pos=" + std::to_string(pos));

            CU(cudaFree(d_dst_tbl));
            CU(cudaFree(d_src_tbl));
            CU(cudaFree(dummy_kv));
            CU(cudaFree(dummy_sh));
            CU(cudaFree(dummy_kv_other));
            CU(cudaFree(dummy_sh_other));
        }
    }
    require(max_abs_diff == 0.0f,
            "split8 attend_tree not bit-exact (max_abs_diff=" + std::to_string(max_abs_diff) +
            ") global=" + std::to_string(global) + " packed=" + std::to_string(packed) +
            " pos=" + std::to_string(pos));
    std::cout << "PASS split8 global=" << global << " packed=" << packed
              << " pos=" << pos << " max_abs_diff=" << max_abs_diff << "\n";

    CU(cudaFree(kv_tree)); CU(cudaFree(kv_ref)); CU(cudaFree(shadow_kv));
    CU(cudaFree(d_pos)); CU(cudaFree(d_err)); CU(cudaFree(d_cnt)); CU(cudaFree(d_path)); CU(cudaFree(d_plan));
    CU(cudaFree(d_q)); CU(cudaFree(d_k)); CU(cudaFree(d_v)); CU(cudaFree(d_gate));
    CU(cudaFree(d_out_tree)); CU(cudaFree(d_out_ref)); CU(cudaFree(d_means));
}

void test_regular_tree_attention_and_commit(bool global, t::KvFormat fmt, int pos) {
    t::init_attention();
    const int heads = 32;
    const int kv_heads = 2;
    const int chunk = 256;
    const int bucket = ((pos + 64 + 255) / 256) * 256;
    const size_t head_bytes = global ? t::kv_global_head_bytes(fmt) : size_t(256);
    const size_t slots = global ? size_t(bucket) : size_t(t::ring);
    const size_t kv_bytes = slots * head_bytes * kv_heads;
    const size_t sh_bytes = size_t(16) * head_bytes * kv_heads;

    std::mt19937 rng(uint32_t(pos * 197 + (global ? 29 : 5) + int(fmt) * 71));
    const d::TreePlan plan = make_branching_plan();

    void *k_tree = nullptr, *v_tree = nullptr, *k_ref = nullptr, *v_ref = nullptr;
    void *sk = nullptr, *sv = nullptr;
    CU(cudaMalloc(&k_tree, kv_bytes)); CU(cudaMalloc(&v_tree, kv_bytes));
    CU(cudaMalloc(&k_ref, kv_bytes));  CU(cudaMalloc(&v_ref, kv_bytes));
    CU(cudaMalloc(&sk, sh_bytes));     CU(cudaMalloc(&sv, sh_bytes));
    CU(cudaMemset(k_tree, 0, kv_bytes)); CU(cudaMemset(v_tree, 0, kv_bytes));
    CU(cudaMemset(k_ref, 0, kv_bytes));  CU(cudaMemset(v_ref, 0, kv_bytes));
    CU(cudaMemset(sk, 0, sh_bytes));     CU(cudaMemset(sv, 0, sh_bytes));

    int *d_pos = nullptr, *d_err = nullptr, *d_cnt = nullptr;
    int8_t *d_path = nullptr;
    d::TreePlan *d_plan = nullptr;
    CU(cudaMalloc(&d_pos, sizeof(int)));
    CU(cudaMalloc(&d_err, sizeof(int)));
    CU(cudaMalloc(&d_cnt, sizeof(int)));
    CU(cudaMalloc(&d_path, 16));
    CU(cudaMalloc(&d_plan, sizeof(d::TreePlan)));
    CU(cudaMemset(d_err, 0, sizeof(int)));
    CU(cudaMemcpy(d_plan, &plan, sizeof(plan), cudaMemcpyHostToDevice));

    const int max_rows = 64;
    B *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr;
    B *d_out_tree = nullptr, *d_out_ref = nullptr;
    t::Partial *d_partial = nullptr;
    CU(cudaMalloc(&d_q, sizeof(B) * max_rows * heads * 128));
    CU(cudaMalloc(&d_k, sizeof(B) * max_rows * kv_heads * 128));
    CU(cudaMalloc(&d_v, sizeof(B) * max_rows * kv_heads * 128));
    CU(cudaMalloc(&d_gate, sizeof(B) * max_rows * heads * 128));
    CU(cudaMalloc(&d_out_tree, sizeof(B) * 16 * heads * 128));
    CU(cudaMalloc(&d_out_ref, sizeof(B) * 16 * heads * 128));
    const int n_splits = ((std::max)(bucket, t::ring + chunk) + chunk - 1) / chunk + 4;
    CU(cudaMalloc(&d_partial, sizeof(t::Partial) * 16 * heads * n_splits));

    std::vector<B> h_q(max_rows * heads * 128), h_k(max_rows * kv_heads * 128),
                   h_v(max_rows * kv_heads * 128);
    for (int p = 0; p < pos; p += max_rows) {
        int m = (std::min)(max_rows, pos - p);
        fill_bf16(h_q, rng); fill_bf16(h_k, rng); fill_bf16(h_v, rng);
        CU(cudaMemcpy(d_pos, &p, sizeof(int), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_q, h_q.data(), sizeof(B) * m * heads * 128, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_k, h_k.data(), sizeof(B) * m * kv_heads * 128, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_v, h_v.data(), sizeof(B) * m * kv_heads * 128, cudaMemcpyHostToDevice));
        t::Cache c{k_tree, v_tree, d_pos, bucket, heads, global, d_err};
        c.fmt = fmt;
        t::prepare(c, m, d_q, d_k, d_v, 0);
    }
    CU(cudaDeviceSynchronize());

    std::vector<B> tq(16 * heads * 128), tk(16 * kv_heads * 128), tv(16 * kv_heads * 128), tg(16 * heads * 128);
    fill_bf16(tq, rng); fill_bf16(tk, rng); fill_bf16(tv, rng); fill_bf16(tg, rng);

    CU(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_q, tq.data(), sizeof(B) * tq.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_k, tk.data(), sizeof(B) * tk.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_v, tv.data(), sizeof(B) * tv.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_gate, tg.data(), sizeof(B) * tg.size(), cudaMemcpyHostToDevice));

    t::Cache c_tree{k_tree, v_tree, d_pos, bucket, heads, global, d_err};
    c_tree.fmt = fmt;
    c_tree.shadow_k = sk;
    c_tree.shadow_v = sv;
    c_tree.tree = d_plan;
    t::prepare(c_tree, 16, d_q, d_k, d_v, 0);
    t::attention(c_tree, 16, chunk, d_q, d_gate, d_out_tree, d_partial, t::Quant{}, 0);
    CU(cudaDeviceSynchronize());

    std::vector<B> out_tree(16 * heads * 128);
    CU(cudaMemcpy(out_tree.data(), d_out_tree, sizeof(B) * out_tree.size(), cudaMemcpyDeviceToHost));

    float max_abs_diff = 0.0f;
    for (int leaf : {15, 13, 9, 0}) {
        auto path = path_to_root(plan, leaf);
        CU(cudaMemcpy(k_ref, k_tree, kv_bytes, cudaMemcpyDeviceToDevice));
        CU(cudaMemcpy(v_ref, v_tree, kv_bytes, cudaMemcpyDeviceToDevice));
        for (size_t step = 0; step < path.size(); ++step) {
            int u = path[step];
            int cur_pos = pos + int(step);
            CU(cudaMemcpy(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_q, tq.data() + u * heads * 128, sizeof(B) * heads * 128, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_k, tk.data() + u * kv_heads * 128, sizeof(B) * kv_heads * 128, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_v, tv.data() + u * kv_heads * 128, sizeof(B) * kv_heads * 128, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_gate, tg.data() + u * heads * 128, sizeof(B) * heads * 128, cudaMemcpyHostToDevice));
            t::Cache c_ref{k_ref, v_ref, d_pos, bucket, heads, global, d_err};
            c_ref.fmt = fmt;
            t::prepare(c_ref, 1, d_q, d_k, d_v, 0);
            t::attention(c_ref, 1, chunk, d_q, d_gate, d_out_ref, d_partial, t::Quant{}, 0);
            CU(cudaDeviceSynchronize());
            std::vector<B> ref_row(heads * 128);
            CU(cudaMemcpy(ref_row.data(), d_out_ref, sizeof(B) * ref_row.size(), cudaMemcpyDeviceToHost));
            for (int col = 0; col < heads * 128; ++col) {
                float diff = std::fabs(float(out_tree[u * heads * 128 + col]) - float(ref_row[col]));
                if (diff > max_abs_diff) max_abs_diff = diff;
            }
        }
        if (leaf == 15) {
            const size_t other_hb = global ? size_t(256) : t::kv_global_head_bytes(fmt);
            const size_t other_slots = global ? size_t(t::ring) : size_t(bucket);
            const size_t other_kv_bytes = other_slots * other_hb * kv_heads;
            const size_t other_sh_bytes = size_t(16) * other_hb * kv_heads;
            void *dk_same = nullptr, *dv_same = nullptr, *sk_same = nullptr, *sv_same = nullptr;
            void *dk_oth = nullptr, *dv_oth = nullptr, *sk_oth = nullptr, *sv_oth = nullptr;
            CU(cudaMalloc(&dk_same, kv_bytes)); CU(cudaMalloc(&dv_same, kv_bytes));
            CU(cudaMalloc(&sk_same, sh_bytes)); CU(cudaMalloc(&sv_same, sh_bytes));
            CU(cudaMalloc(&dk_oth, other_kv_bytes)); CU(cudaMalloc(&dv_oth, other_kv_bytes));
            CU(cudaMalloc(&sk_oth, other_sh_bytes)); CU(cudaMalloc(&sv_oth, other_sh_bytes));
            CU(cudaMemset(dk_same, 0, kv_bytes)); CU(cudaMemset(dv_same, 0, kv_bytes));
            CU(cudaMemset(sk_same, 0, sh_bytes)); CU(cudaMemset(sv_same, 0, sh_bytes));
            CU(cudaMemset(dk_oth, 0, other_kv_bytes)); CU(cudaMemset(dv_oth, 0, other_kv_bytes));
            CU(cudaMemset(sk_oth, 0, other_sh_bytes)); CU(cudaMemset(sv_oth, 0, other_sh_bytes));

            void *h_dk[52], *h_dv[52], *h_sk[52], *h_sv[52];
            int target_layer = global ? 3 : 0;
            for (int l = 0; l < 52; ++l) {
                bool lg = (l % 4 == 3);
                if (l == target_layer) {
                    h_dk[l] = k_tree; h_dv[l] = v_tree; h_sk[l] = sk; h_sv[l] = sv;
                } else if (lg == global) {
                    h_dk[l] = dk_same; h_dv[l] = dv_same; h_sk[l] = sk_same; h_sv[l] = sv_same;
                } else {
                    h_dk[l] = dk_oth; h_dv[l] = dv_oth; h_sk[l] = sk_oth; h_sv[l] = sv_oth;
                }
            }
            void **d_dk = nullptr, **d_dv = nullptr, **d_sk = nullptr, **d_sv = nullptr;
            CU(cudaMalloc(&d_dk, sizeof(h_dk))); CU(cudaMalloc(&d_dv, sizeof(h_dv)));
            CU(cudaMalloc(&d_sk, sizeof(h_sk))); CU(cudaMalloc(&d_sv, sizeof(h_sv)));
            CU(cudaMemcpy(d_dk, h_dk, sizeof(h_dk), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_dv, h_dv, sizeof(h_dv), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_sk, h_sk, sizeof(h_sk), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_sv, h_sv, sizeof(h_sv), cudaMemcpyHostToDevice));

            int cnt = int(path.size());
            std::vector<int8_t> h_path(16, 0);
            for (int i = 0; i < cnt; ++i) h_path[i] = static_cast<int8_t>(path[i]);
            CU(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_cnt, &cnt, sizeof(int), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_path, h_path.data(), 16, cudaMemcpyHostToDevice));

            t::commit_tree_kv_regular(d_dk, d_dv, d_sk, d_sv, d_pos, d_err, d_cnt, d_path, kv_heads, fmt, 0);
            CU(cudaDeviceSynchronize());

            if (global && fmt == t::KvFormat::Fp16 && pos == 249) {
                cudaEvent_t ev0, ev1;
                CU(cudaEventCreate(&ev0));
                CU(cudaEventCreate(&ev1));
                for (int w = 0; w < 20; ++w)
                    t::commit_tree_kv_regular(d_dk, d_dv, d_sk, d_sv, d_pos, d_err, d_cnt, d_path, kv_heads, fmt, 0);
                CU(cudaEventRecord(ev0, 0));
                for (int it = 0; it < 200; ++it)
                    t::commit_tree_kv_regular(d_dk, d_dv, d_sk, d_sv, d_pos, d_err, d_cnt, d_path, kv_heads, fmt, 0);
                CU(cudaEventRecord(ev1, 0));
                CU(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CU(cudaEventElapsedTime(&ms, ev0, ev1));
                std::cout << "commit_tree_kv_regular_us=" << (ms * 1000.0f / 200.0f) << "\n";
                CU(cudaEventDestroy(ev0));
                CU(cudaEventDestroy(ev1));
            }

            std::vector<uint8_t> hk_tree(kv_bytes), hk_ref(kv_bytes), hv_tree(kv_bytes), hv_ref(kv_bytes);
            CU(cudaMemcpy(hk_tree.data(), k_tree, kv_bytes, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(hk_ref.data(), k_ref, kv_bytes, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(hv_tree.data(), v_tree, kv_bytes, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(hv_ref.data(), v_ref, kv_bytes, cudaMemcpyDeviceToHost));
            require(std::memcmp(hk_tree.data(), hk_ref.data(), kv_bytes) == 0 &&
                    std::memcmp(hv_tree.data(), hv_ref.data(), kv_bytes) == 0,
                    "commit_tree_kv_regular KV bytes differ from M=1 AR");

            CU(cudaFree(d_dk)); CU(cudaFree(d_dv)); CU(cudaFree(d_sk)); CU(cudaFree(d_sv));
            CU(cudaFree(dk_same)); CU(cudaFree(dv_same)); CU(cudaFree(sk_same)); CU(cudaFree(sv_same));
            CU(cudaFree(dk_oth)); CU(cudaFree(dv_oth)); CU(cudaFree(sk_oth)); CU(cudaFree(sv_oth));
        }
    }
    require(max_abs_diff == 0.0f,
            "regular flash_tree not bit-exact (max_abs_diff=" + std::to_string(max_abs_diff) + ")");
    std::cout << "PASS regular global=" << global << " fmt=" << int(fmt)
              << " pos=" << pos << " max_abs_diff=" << max_abs_diff << "\n";

    CU(cudaFree(k_tree)); CU(cudaFree(v_tree)); CU(cudaFree(k_ref)); CU(cudaFree(v_ref));
    CU(cudaFree(sk)); CU(cudaFree(sv));
    CU(cudaFree(d_pos)); CU(cudaFree(d_err)); CU(cudaFree(d_cnt)); CU(cudaFree(d_path)); CU(cudaFree(d_plan));
    CU(cudaFree(d_q)); CU(cudaFree(d_k)); CU(cudaFree(d_v)); CU(cudaFree(d_gate));
    CU(cudaFree(d_out_tree)); CU(cudaFree(d_out_ref)); CU(cudaFree(d_partial));
}
void test_selector_degenerate_gpu() {
    d::State *d_state = nullptr;
    d::Candidate *d_cands = nullptr;
    float *d_lattice = nullptr, *d_logp = nullptr;
    d::TreePlan *d_plan = nullptr;
    CU(cudaMalloc(&d_state, sizeof(d::State)));
    CU(cudaMalloc(&d_cands, sizeof(d::Candidate) * 15 * 16));
    CU(cudaMalloc(&d_lattice, sizeof(float) * 15 * 16 * 16));
    CU(cudaMalloc(&d_logp, sizeof(float) * 15 * 16 * 16));
    CU(cudaMalloc(&d_plan, sizeof(d::TreePlan)));

    d::State h_state{77, 0, 0, 64, 0, 0};
    std::vector<d::Candidate> h_cands(15 * 16);
    for (int r = 0; r < 15; ++r)
        for (int j = 0; j < 16; ++j)
            h_cands[r * 16 + j] = {0.f, 5000 + r * 32 + j};
    CU(cudaMemcpy(d_state, &h_state, sizeof(h_state), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_cands, h_cands.data(), sizeof(d::Candidate) * 15 * 16, cudaMemcpyHostToDevice));

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;

    auto run_and_check = [&](const std::vector<float>& lat, int req_n, int expected_n, int expected_depth1_slot) {
        CU(cudaMemcpy(d_lattice, lat.data(), sizeof(float) * lat.size(), cudaMemcpyHostToDevice));
        d::TreePlan p1{}, p2{};
        d::build_pastree(d_state, d_cands, d_lattice, d_logp, d_plan, req_n, 0);
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(&p1, d_plan, sizeof(p1), cudaMemcpyDeviceToHost));
        std::vector<float> h_lp(lat.size());
        CU(cudaMemcpy(h_lp.data(), d_logp, sizeof(float) * h_lp.size(), cudaMemcpyDeviceToHost));
        for (float v : h_lp) require(std::isfinite(v), "log_softmax_lattice produced non-finite logp");

        d::build_pastree(d_state, d_cands, d_lattice, d_logp, d_plan, req_n, 0);
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(&p2, d_plan, sizeof(p2), cudaMemcpyDeviceToHost));
        require(std::memcmp(&p1, &p2, sizeof(p1)) == 0, "degenerate GPU build_pastree not deterministic");
        require(p1.count == expected_n, "unexpected clamped tree_n");
        require(p1.ids[0] == h_state.anchor && p1.parent[0] == -1 && p1.depth[0] == 0 && p1.anc_mask[0] == 1u,
                "invalid root in degenerate GPU tree");
        for (int u = 1; u < expected_n; ++u) {
            int par = int(p1.parent[u]);
            require(par >= 0 && par < u && int(p1.depth[u]) == int(p1.depth[par]) + 1,
                    "invalid parent/depth in degenerate GPU tree");
            require(p1.anc_mask[u] == (p1.anc_mask[par] | (1u << u)), "invalid anc_mask in degenerate GPU tree");
        }
        if (expected_depth1_slot >= 0 && expected_n >= 2) {
            require(p1.ids[1] == h_cands[expected_depth1_slot].id,
                    "expected finite/winning slot not selected at depth 1");
        }
    };

    // 1. All -Inf
    run_and_check(std::vector<float>(15 * 16 * 16, ninf), 16, 16, 0);
    // 2. All NaN
    run_and_check(std::vector<float>(15 * 16 * 16, qnan), 16, 16, 0);
    // 3. Single NaN in slot 1 with strong finite slot 15
    {
        std::vector<float> lat(15 * 16 * 16, 0.0f);
        lat[1] = qnan;
        lat[15] = 20.0f;
        run_and_check(lat, 16, 16, 15);
    }
    // 4. Single +Inf in slot 7 alongside NaN and finite entries
    {
        std::vector<float> lat(15 * 16 * 16, 0.0f);
        lat[2] = qnan;
        lat[7] = pinf;
        lat[15] = 25.0f;
        run_and_check(lat, 16, 16, 7);
    }
    // 5. Out-of-range tree widths clamped safely
    {
        std::vector<float> lat(15 * 16 * 16, ninf);
        run_and_check(lat, -7, 1, -1);
        run_and_check(lat, 0, 1, -1);
        run_and_check(lat, 1, 1, -1);
        run_and_check(lat, 32, 32, 0);
        run_and_check(lat, 99, 32, 0);
    }

    std::cout << "PASS degenerate GPU selector (NaN/+Inf/-Inf/width clamping)\n";
    CU(cudaFree(d_state));
    CU(cudaFree(d_cands));
    CU(cudaFree(d_lattice));
    CU(cudaFree(d_logp));
    CU(cudaFree(d_plan));
}

} // namespace

int main() {
    try {
        test_gpu_selector_and_timing();
        test_selector_degenerate_gpu();
        test_commit_tree_kernel();
        // Test split8 (KVBlock + KVPacked) across 32/64/256/2048/2560 boundaries.
        for (int pos : {0, 27, 58, 249, 2042, 2554}) {
            test_split8_tree_attention_and_commit(false, false, pos);
        }
        for (int pos : {0, 27, 58, 249, 2042}) {
            test_split8_tree_attention_and_commit(true, false, pos);
            test_split8_tree_attention_and_commit(true, true, pos);
        }
        // Test regular KV across ALL 5 global formats + local BF16 across 16/256/2048/ring boundaries.
        for (int pos : {0, 12, 249, 2042, 2170}) {
            test_regular_tree_attention_and_commit(false, t::KvFormat::Q4, pos);
        }
        for (t::KvFormat fmt : {t::KvFormat::Q4, t::KvFormat::Int8, t::KvFormat::Fp8, t::KvFormat::Fp16, t::KvFormat::Bf16}) {
            test_regular_tree_attention_and_commit(true, fmt, 12);
            test_regular_tree_attention_and_commit(true, fmt, 249);
            test_regular_tree_attention_and_commit(true, fmt, 2042);
        }
        std::cout << "PASS test_pastree_gpu\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL test_pastree_gpu: " << e.what() << "\n";
        return 1;
    }
}
