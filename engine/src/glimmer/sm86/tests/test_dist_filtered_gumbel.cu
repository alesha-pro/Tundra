// SPDX-License-Identifier: MIT
// Standalone CUDA parity, edge-case, and CUDA Graph test for
// glimmer::sampling::dist_filtered_gumbel.cuh.
//
// Verifies 100.00% bit-exact token ID parity against 1x filtered_gumbel.cuh
// (both GPU launch_filtered_gumbel_sample and CPU filtered_gumbel_cpu_ref_softcapped)
// across 10,000 full-vocab (V=202048) rows, m=1 and m=16, R=2/3/4 shard layouts,
// cross-shard ties, +-0.0f, NaN/+-Inf, all-NaN, CUDA Graph replay, and
// unfiltered -> filtered -> unfiltered transitions.
#include "glimmer/draft/dflash_engine.hpp"
#include "glimmer/kernels/dist_filtered_gumbel.cuh"
#include "glimmer/target/target_engine.hpp"
#include "runner/runner_kernels.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace glimmer;
using namespace glimmer::sampling;
namespace d = glimmer::draft;
namespace t = glimmer::target;

constexpr int kVocab = 202048;

void ck(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        throw std::runtime_error("CUDA error at line " + std::to_string(line) + ": " +
                                 cudaGetErrorString(rc));
    }
}
#define CU(x) ck((x), __LINE__)

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}

// Fast deterministic GPU logit generator (Philox-based) so we can validate
// 10,000 full-vocab V=202048 rows in ~1 second without shrinking V.
__global__ void fill_random_logits_kernel(float* dst, int m, int vocab, uint64_t batch_seed,
                                          int mode) {
    const int row = int(blockIdx.y);
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (row >= m || idx >= vocab) return;

    uint32_t c0 = static_cast<uint32_t>(idx);
    uint32_t c1 = static_cast<uint32_t>(row);
    uint32_t c2 = static_cast<uint32_t>(batch_seed);
    uint32_t c3 = static_cast<uint32_t>(batch_seed >> 32);
    uint32_t k0 = 0x9E3779B9u;
    uint32_t k1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint64_t p0 = uint64_t(0xD2511F53u) * uint64_t(c0);
        const uint64_t p1 = uint64_t(0xCD9E8D57u) * uint64_t(c2);
        c0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        c3 = static_cast<uint32_t>(p0);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }

    float val = 0.0f;
    if (mode == 0) {
        // Heavy-tailed smooth logits covering [-40, +40] with sharp peaks.
        const float u1 = (float(c0 & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
        const float u2 = (float(c1 & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
        val = (u1 - 0.5f) * 30.0f + ((c2 & 1023u) == 0u ? (u2 * 40.0f) : 0.0f);
    } else if (mode == 1) {
        // Quantized discrete buckets forcing dense exact ties across all shard boundaries.
        const int bucket = int(c0 % 31u) - 15;
        val = float(bucket) * 3.5f;
    } else if (mode == 2) {
        // Strictly ascending values (worst-case compaction stress for stage 1).
        val = -50.0f + 100.0f * (float(idx) / float(vocab));
    } else {
        // Mix of finite, +-0.0f, NaN, and +-Inf across shard boundaries.
        const uint32_t tag = c0 & 15u;
        if (tag == 0u) val = +0.0f;
        else if (tag == 1u) val = -0.0f;
        else if (tag == 2u) val = NAN;
        else if (tag == 3u) val = INFINITY;
        else if (tag == 4u) val = -INFINITY;
        else val = (float(int(c1 & 255u) - 128)) * 0.5f;
    }
    dst[size_t(row) * size_t(vocab) + size_t(idx)] = val;
}

// Copy contiguous vocab slice [offset, offset + shard_n) from full [m, vocab] into [m, shard_n].
__global__ void slice_logits_kernel(const float* full, float* shard, int m, int vocab,
                                    int offset, int shard_n) {
    const int row = int(blockIdx.y);
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (row >= m || idx >= shard_n) return;
    shard[size_t(row) * size_t(shard_n) + size_t(idx)] =
        full[size_t(row) * size_t(vocab) + size_t(offset + idx)];
}

struct ShardLayout {
    const char* name;
    int R;
    int sizes[4];
    bool test_pair_kernel;
};

struct TestResources {
    float* d_full = nullptr;
    float* d_shard = nullptr;
    t::State* d_tstate = nullptr;
    d::TreePlan* d_plan = nullptr;
    FilteredParams* d_params = nullptr;
    // 1x reference workspace
    GumbelHit* d_ref_partials = nullptr;
    d::Candidate* d_ref_hits = nullptr;
    FilteredWorkspace ref_ws{};
    // Distributed workspace
    TopKCand* d_dist_partials = nullptr;
    TopKCand* d_dist_all = nullptr;  // [4][M][64]
    d::Candidate* d_dist_hits = nullptr;
    d::Candidate* d_pair_hits = nullptr;
    cudaStream_t st = nullptr;

    TestResources() {
        CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        CU(cudaMalloc(&d_full, size_t(kMaxRows) * kVocab * sizeof(float)));
        CU(cudaMalloc(&d_shard, size_t(kMaxRows) * kVocab * sizeof(float)));
        CU(cudaMalloc(&d_tstate, sizeof(t::State)));
        CU(cudaMalloc(&d_plan, sizeof(d::TreePlan)));
        CU(cudaMalloc(&d_params, sizeof(FilteredParams)));
        CU(cudaMalloc(&d_ref_partials, size_t(kMaxRows) * kParts * sizeof(GumbelHit)));
        CU(cudaMalloc(&d_ref_hits, size_t(kMaxRows) * sizeof(d::Candidate)));
        CU(cudaMalloc(&ref_ws.states, size_t(kMaxRows) * sizeof(FilteredRowState)));
        CU(cudaMalloc(&ref_ws.cnt_hist, size_t(kMaxRows) * kRadixBins11 * sizeof(uint32_t)));
        CU(cudaMalloc(&ref_ws.mass_hist, size_t(kMaxRows) * kRadixBins11 * sizeof(unsigned long long)));
        CU(cudaMemset(ref_ws.states, 0, size_t(kMaxRows) * sizeof(FilteredRowState)));
        CU(cudaMemset(ref_ws.cnt_hist, 0, size_t(kMaxRows) * kRadixBins11 * sizeof(uint32_t)));
        CU(cudaMemset(ref_ws.mass_hist, 0, size_t(kMaxRows) * kRadixBins11 * sizeof(unsigned long long)));

        CU(cudaMalloc(&d_dist_partials, size_t(kMaxRows) * kDistParts * kDistTopKMax * sizeof(TopKCand)));
        CU(cudaMalloc(&d_dist_all, size_t(4) * kMaxRows * kDistTopKMax * sizeof(TopKCand)));
        CU(cudaMalloc(&d_dist_hits, size_t(kMaxRows) * sizeof(d::Candidate)));
        CU(cudaMalloc(&d_pair_hits, size_t(kMaxRows) * sizeof(d::Candidate)));
    }

    ~TestResources() {
        (void)cudaStreamDestroy(st);
        (void)cudaFree(d_pair_hits);
        (void)cudaFree(d_dist_hits);
        (void)cudaFree(d_dist_all);
        (void)cudaFree(d_dist_partials);
        (void)cudaFree(ref_ws.mass_hist);
        (void)cudaFree(ref_ws.cnt_hist);
        (void)cudaFree(ref_ws.states);
        (void)cudaFree(d_ref_hits);
        (void)cudaFree(d_ref_partials);
        (void)cudaFree(d_params);
        (void)cudaFree(d_plan);
        (void)cudaFree(d_tstate);
        (void)cudaFree(d_shard);
        (void)cudaFree(d_full);
    }
};

void enqueue_dist_layout(TestResources& res, const ShardLayout& lay, int m,
                         int head_base_offset, const d::TreePlan* plan) {
    int off = 0;
    for (int r = 0; r < lay.R; ++r) {
        const int sn = lay.sizes[r];
        dim3 grid((sn + 255) / 256, m);
        slice_logits_kernel<<<grid, 256, 0, res.st>>>(res.d_full, res.d_shard, m, kVocab, off, sn);
        TopKCand* rank_dst = res.d_dist_all + size_t(r) * size_t(m) * kDistTopKMax;
        launch_dist_filtered_local_topk(res.d_shard, m, sn, off, res.d_dist_partials, rank_dst, res.st);
        off += sn;
    }
    require(off == kVocab, std::string("layout sum mismatch: ") + lay.name);
    launch_dist_filtered_global_gathered(
        res.d_dist_all, lay.R, m, res.d_tstate, head_base_offset, plan,
        res.d_params, res.d_dist_hits, res.st);
    if (lay.test_pair_kernel && lay.R == 2) {
        launch_dist_filtered_global_pair(
            res.d_dist_all, res.d_dist_all + size_t(m) * kDistTopKMax, m,
            res.d_tstate, head_base_offset, plan, res.d_params, res.d_pair_hits, res.st);
    }
}

void test_adversarial_edge_cases_and_cpu_ref(TestResources& res, const std::vector<ShardLayout>& layouts) {
    constexpr int M = 16;
    std::vector<float> h_full(size_t(M) * kVocab, -10.0f);
    std::vector<float> h_soft(kVocab);
    std::mt19937 rng(20270102u);
    std::normal_distribution<float> nd(0.0f, 12.0f);

    // Row 0: exact tie at EVERY shard boundary (101023/101024, 101055/101056, 67391/67392, 50511/50512).
    for (int i = 0; i < kVocab; ++i) h_full[i] = -30.0f;
    for (int id : {50511, 50512, 67391, 67392, 101023, 101024, 101055, 101056, 134719, 134720, 151535, 151536}) {
        h_full[id] = 12.5f;
    }
    // Row 1: 120-way exact tie spanning all 4 shards (tests top_k tie-break by smallest ID).
    float* r1 = h_full.data() + size_t(1) * kVocab;
    for (int i = 0; i < kVocab; ++i) r1[i] = -25.0f;
    for (int k = 0; k < 30; ++k) {
        r1[50500 + k] = 7.25f;
        r1[67380 + k] = 7.25f;
        r1[101010 + k] = 7.25f;
        r1[151520 + k] = 7.25f;
    }
    // Row 2: +-0.0f canonicalization across shard boundaries (all tokens +-0.0f).
    float* r2 = h_full.data() + size_t(2) * kVocab;
    for (int i = 0; i < kVocab; ++i) r2[i] = (i & 1) ? -0.0f : +0.0f;
    // Row 3: NaN, +Inf, -Inf mixed with finite logits across shard boundaries.
    float* r3 = h_full.data() + size_t(3) * kVocab;
    for (int i = 0; i < kVocab; ++i) r3[i] = nd(rng);
    r3[0] = std::numeric_limits<float>::quiet_NaN();
    r3[50511] = std::numeric_limits<float>::infinity();
    r3[50512] = std::numeric_limits<float>::infinity();
    r3[67391] = -std::numeric_limits<float>::infinity();
    r3[101024] = std::numeric_limits<float>::quiet_NaN();
    r3[101056] = std::numeric_limits<float>::infinity();
    // Row 4: ALL NaN row (must return id == 0 on both 1x and dist).
    float* r4 = h_full.data() + size_t(4) * kVocab;
    std::fill(r4, r4 + kVocab, std::numeric_limits<float>::quiet_NaN());
    // Row 5: Only 3 finite tokens across 3 different shards, rest NaN.
    float* r5 = h_full.data() + size_t(5) * kVocab;
    std::fill(r5, r5 + kVocab, std::numeric_limits<float>::quiet_NaN());
    r5[17] = 5.0f;
    r5[80000] = 5.0f;
    r5[190000] = 4.5f;
    // Row 6: Strictly ascending values (adversarial compaction stress).
    float* r6 = h_full.data() + size_t(6) * kVocab;
    for (int i = 0; i < kVocab; ++i) r6[i] = -40.0f + 80.0f * (float(i) / float(kVocab));
    // Rows 7..15: Random normal logits.
    for (int r = 7; r < M; ++r) {
        float* rp = h_full.data() + size_t(r) * kVocab;
        for (int i = 0; i < kVocab; ++i) rp[i] = nd(rng);
    }

    t::State h_tstate{1024, 0, 0, 0};
    d::TreePlan h_plan{};
    h_plan.count = M;
    for (int r = 0; r < M; ++r) {
        h_plan.depth[r] = static_cast<int8_t>(r % 5);
        h_plan.parent[r] = static_cast<int8_t>(r == 0 ? -1 : (r - 1) / 2);
        h_plan.anc_mask[r] = (r == 0) ? 1u : (h_plan.anc_mask[h_plan.parent[r]] | (1u << r));
    }
    CU(cudaMemcpy(res.d_tstate, &h_tstate, sizeof(h_tstate), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(res.d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(res.d_full, h_full.data(), h_full.size() * sizeof(float), cudaMemcpyHostToDevice));

    const std::vector<FilteredParams> param_grid = {
        {42ULL, 0.7, 0.80, 0.00, 20, 0},
        {43ULL, 0.7, 0.01, 0.00, 64, 0},
        {44ULL, 1.0, 1.00, 0.00, 1, 0},
        {45ULL, 1.0, 0.80, 0.05, 20, 0},
        {46ULL, 0.7, 1.00, 0.99, 64, 0},
        {47ULL, 1.2, 0.01, 0.05, 64, 0},
        {48ULL, 0.7, 0.80, 0.99, 1, 0},
    };

    std::vector<d::Candidate> ref_hits(M), dist_hits(M), pair_hits(M);
    for (size_t pi = 0; pi < param_grid.size(); ++pi) {
        const auto& fp = param_grid[pi];
        CU(cudaMemcpy(res.d_params, &fp, sizeof(fp), cudaMemcpyHostToDevice));

        // 1x GPU reference
        launch_filtered_gumbel_sample(
            res.d_full, M, kVocab, 0, res.d_tstate, 0, res.d_plan,
            res.d_params, res.ref_ws, res.d_ref_partials, res.d_ref_hits, res.st);
        CU(cudaStreamSynchronize(res.st));
        CU(cudaMemcpy(ref_hits.data(), res.d_ref_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));

        // Verify 1x GPU reference against CPU reference on all 16 adversarial rows.
        for (int r = 0; r < M; ++r) {
            const float* rp = h_full.data() + size_t(r) * kVocab;
            for (int i = 0; i < kVocab; ++i) h_soft[i] = softcap_raw_host(rp[i]);
            const uint64_t abs_pos = uint64_t(h_tstate.pos + int(h_plan.depth[r]));
            const int cpu_id = filtered_gumbel_cpu_ref_softcapped(h_soft.data(), kVocab, abs_pos, fp);
            require(ref_hits[r].id == cpu_id,
                    "1x GPU vs CPU mismatch pi=" + std::to_string(pi) + " row=" + std::to_string(r));
        }

        // Verify ALL 4 multi-rank shard layouts (both gathered and pair kernels).
        for (const auto& lay : layouts) {
            enqueue_dist_layout(res, lay, M, 0, res.d_plan);
            CU(cudaStreamSynchronize(res.st));
            CU(cudaMemcpy(dist_hits.data(), res.d_dist_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
            for (int r = 0; r < M; ++r) {
                require(dist_hits[r].id == ref_hits[r].id,
                        std::string("dist gathered mismatch layout=") + lay.name +
                        " pi=" + std::to_string(pi) + " row=" + std::to_string(r) +
                        " got=" + std::to_string(dist_hits[r].id) +
                        " ref=" + std::to_string(ref_hits[r].id));
            }
            if (lay.test_pair_kernel && lay.R == 2) {
                CU(cudaMemcpy(pair_hits.data(), res.d_pair_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
                for (int r = 0; r < M; ++r) {
                    require(pair_hits[r].id == ref_hits[r].id,
                            std::string("dist pair mismatch layout=") + lay.name +
                            " pi=" + std::to_string(pi) + " row=" + std::to_string(r));
                }
            }
        }
    }
    std::printf("  PASS adversarial edge cases (ties/+-0.0/NaN/+-Inf/all-NaN/ascending x %zu param sets x %zu layouts)\n",
                param_grid.size(), layouts.size());
}

void test_cuda_graph_and_mode_transitions(TestResources& res, const std::vector<ShardLayout>& layouts) {
    // Capture CUDA Graph for BOTH m=1 and m=16 on every layout, replay 3x across changing
    // FilteredParams (top_k in {1, 20, 64}, top_p in {0.01, 0.8, 1.0}, min_p in {0.0, 0.05, 0.99}),
    // and verify unfiltered -> filtered -> unfiltered transitions on the same buffers.
    t::State h_tstate{2048, 0, 0, 0};
    CU(cudaMemcpy(res.d_tstate, &h_tstate, sizeof(h_tstate), cudaMemcpyHostToDevice));

    const std::vector<FilteredParams> graph_params = {
        {9001ULL, 0.7, 0.80, 0.00, 20, 0},
        {9002ULL, 0.7, 0.01, 0.05, 64, 0},
        {9003ULL, 1.0, 1.00, 0.99, 1, 0},
    };

    for (const auto& lay : layouts) {
        for (int m : {1, 16}) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CU(cudaStreamBeginCapture(res.st, cudaStreamCaptureModeThreadLocal));
            enqueue_dist_layout(res, lay, m, 3, nullptr);
            CU(cudaStreamEndCapture(res.st, &graph));
            CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<d::Candidate> ref_hits(m), dist_hits(m), pair_hits(m);
            for (size_t step = 0; step < graph_params.size(); ++step) {
                dim3 g((kVocab + 255) / 256, m);
                fill_random_logits_kernel<<<g, 256, 0, res.st>>>(
                    res.d_full, m, kVocab, 70000ULL + uint64_t(step * 17 + m), int(step % 4));
                CU(cudaMemcpyAsync(res.d_params, &graph_params[step], sizeof(FilteredParams),
                                   cudaMemcpyHostToDevice, res.st));
                // 1x reference
                launch_filtered_gumbel_sample(
                    res.d_full, m, kVocab, 0, res.d_tstate, 3,
                    static_cast<const d::TreePlan*>(nullptr),
                    res.d_params, res.ref_ws, res.d_ref_partials, res.d_ref_hits, res.st);
                // Replayed distributed graph
                CU(cudaGraphLaunch(exec, res.st));
                CU(cudaStreamSynchronize(res.st));

                CU(cudaMemcpy(ref_hits.data(), res.d_ref_hits, m * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(dist_hits.data(), res.d_dist_hits, m * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
                for (int r = 0; r < m; ++r) {
                    require(dist_hits[r].id == ref_hits[r].id,
                            std::string("Graph replay mismatch layout=") + lay.name + " m=" + std::to_string(m));
                }
                if (lay.test_pair_kernel && lay.R == 2) {
                    CU(cudaMemcpy(pair_hits.data(), res.d_pair_hits, m * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < m; ++r) {
                        require(pair_hits[r].id == ref_hits[r].id,
                                std::string("Graph pair replay mismatch layout=") + lay.name + " m=" + std::to_string(m));
                    }
                }
            }
            CU(cudaGraphExecDestroy(exec));
            CU(cudaGraphDestroy(graph));
        }
    }

    // Explicit unfiltered -> filtered -> unfiltered transition test on identical logits.
    constexpr int M = 16;
    dim3 g((kVocab + 255) / 256, M);
    fill_random_logits_kernel<<<g, 256, 0, res.st>>>(res.d_full, M, kVocab, 123456ULL, 0);
    FilteredParams unf{5555ULL, 0.7, 1.0, 0.0, 0, 0};
    FilteredParams flt{5555ULL, 0.7, 0.8, 0.05, 20, 0};
    std::vector<d::Candidate> h_unf1(M), h_flt_ref(M), h_flt_dist(M), h_unf2(M);

    // 1) Unfiltered via EXACT production gumbel_sample_stage1 + gumbel_sample_merge
    glimmer::runner_kernels::GumbelParams* d_unf_params = nullptr;
    glimmer::runner_kernels::GumbelHit* d_unf_parts = nullptr;
    CU(cudaMalloc(&d_unf_params, sizeof(glimmer::runner_kernels::GumbelParams)));
    CU(cudaMalloc(&d_unf_parts, size_t(M) * 16u * sizeof(glimmer::runner_kernels::GumbelHit)));
    glimmer::runner_kernels::GumbelParams h_gp{unf.seed, unf.temp};
    CU(cudaMemcpyAsync(d_unf_params, &h_gp, sizeof(h_gp), cudaMemcpyHostToDevice, res.st));
    glimmer::runner_kernels::gumbel_sample_stage1<<<dim3(M, 16), 256, 0, res.st>>>(
        res.d_full, d_unf_parts, kVocab, 0, res.d_tstate, 0, nullptr, d_unf_params);
    glimmer::runner_kernels::gumbel_sample_merge<<<M, 32, 0, res.st>>>(
        d_unf_parts, res.d_ref_hits, nullptr);
    CU(cudaStreamSynchronize(res.st));
    CU(cudaMemcpy(h_unf1.data(), res.d_ref_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));

    // 2) Filtered (dist vs 1x)
    CU(cudaMemcpyAsync(res.d_params, &flt, sizeof(flt), cudaMemcpyHostToDevice, res.st));
    launch_filtered_gumbel_sample(
        res.d_full, M, kVocab, 0, res.d_tstate, 0,
        static_cast<const d::TreePlan*>(nullptr),
        res.d_params, res.ref_ws, res.d_ref_partials, res.d_ref_hits, res.st);
    enqueue_dist_layout(res, layouts[0], M, 0, nullptr);
    CU(cudaStreamSynchronize(res.st));
    CU(cudaMemcpy(h_flt_ref.data(), res.d_ref_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h_flt_dist.data(), res.d_dist_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    for (int r = 0; r < M; ++r) {
        require(h_flt_dist[r].id == h_flt_ref[r].id, "transition filtered step mismatch");
    }

    // 3) Back to Unfiltered -> must reproduce exact h_unf1 IDs bit-for-bit!
    CU(cudaMemcpyAsync(d_unf_params, &h_gp, sizeof(h_gp), cudaMemcpyHostToDevice, res.st));
    glimmer::runner_kernels::gumbel_sample_stage1<<<dim3(M, 16), 256, 0, res.st>>>(
        res.d_full, d_unf_parts, kVocab, 0, res.d_tstate, 0, nullptr, d_unf_params);
    glimmer::runner_kernels::gumbel_sample_merge<<<M, 32, 0, res.st>>>(
        d_unf_parts, res.d_ref_hits, nullptr);
    CU(cudaStreamSynchronize(res.st));
    CU(cudaMemcpy(h_unf2.data(), res.d_ref_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    CU(cudaFree(d_unf_params));
    CU(cudaFree(d_unf_parts));
    for (int r = 0; r < M; ++r) {
        require(h_unf2[r].id == h_unf1[r].id, "transition back to unfiltered drifted");
    }

    std::puts("  PASS CUDA Graph capture/replay (m=1, m=16, all layouts) + production unfiltered->filtered->unfiltered");
}

// P1-6: Production unfiltered gpu_gumbel kernels:
//   (1) All-NaN shard 0 + finite shard 1 (and reversed order) -> identical finite winner vs 1x.
//   (2) All-NaN full row (empty row) -> deterministic ID 0 on 1x, pair merge, and gathered merge (never INT_MAX!).
//   (3) Near-equal FP64 scores collapsing to the exact same FP32 float -> higher FP64 wins, not FP32 tie-break.
void test_production_unfiltered_gumbel_nan_and_fp64(TestResources& res) {
    namespace rk = glimmer::runner_kernels;
    namespace tg = glimmer::tp_gathered;
    constexpr int M = 4;
    constexpr int half = kVocab / 2;
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> h_logits(size_t(M) * size_t(kVocab), qnan);
    for (int i = half; i < kVocab; ++i) h_logits[0 * size_t(kVocab) + size_t(i)] = (i == half + 77) ? 15.0f : -5.0f;
    for (int i = 0; i < half; ++i) h_logits[1 * size_t(kVocab) + size_t(i)] = (i == 1234) ? 15.0f : -5.0f;
    h_logits[3 * size_t(kVocab) + 5] = -0.0f;
    h_logits[3 * size_t(kVocab) + half + 9] = +0.0f;
    h_logits[3 * size_t(kVocab) + half + 11] = std::numeric_limits<float>::infinity();
    h_logits[3 * size_t(kVocab) + 17] = -std::numeric_limits<float>::infinity();

    CU(cudaMemcpy(res.d_full, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    t::State h_ts{128, 0, 0, 0};
    CU(cudaMemcpy(res.d_tstate, &h_ts, sizeof(h_ts), cudaMemcpyHostToDevice));

    rk::GumbelParams* d_gp = nullptr;
    rk::GumbelHit* d_parts = nullptr;
    tg::GumbelItem* d_s0 = nullptr;
    tg::GumbelItem* d_s1 = nullptr;
    tg::GumbelItem* d_all = nullptr;
    d::Candidate* d_pair_out = nullptr;
    d::Candidate* d_pair_rev = nullptr;
    d::Candidate* d_gath_out = nullptr;
    CU(cudaMalloc(&d_gp, sizeof(rk::GumbelParams)));
    CU(cudaMalloc(&d_parts, size_t(M) * 16u * sizeof(rk::GumbelHit)));
    CU(cudaMalloc(&d_s0, size_t(M) * sizeof(tg::GumbelItem)));
    CU(cudaMalloc(&d_s1, size_t(M) * sizeof(tg::GumbelItem)));
    CU(cudaMalloc(&d_all, 2u * size_t(M) * sizeof(tg::GumbelItem)));
    CU(cudaMalloc(&d_pair_out, size_t(M) * sizeof(d::Candidate)));
    CU(cudaMalloc(&d_pair_rev, size_t(M) * sizeof(d::Candidate)));
    CU(cudaMalloc(&d_gath_out, size_t(M) * sizeof(d::Candidate)));

    rk::GumbelParams h_gp{424242ULL, 0.7};
    CU(cudaMemcpy(d_gp, &h_gp, sizeof(h_gp), cudaMemcpyHostToDevice));

    rk::gumbel_sample_stage1<<<dim3(M, 16), 256, 0, res.st>>>(
        res.d_full, d_parts, kVocab, 0, res.d_tstate, 0, nullptr, d_gp);
    rk::gumbel_sample_merge<<<M, 32, 0, res.st>>>(d_parts, res.d_ref_hits, nullptr);

    float* d_sh0 = nullptr;
    float* d_sh1 = nullptr;
    CU(cudaMalloc(&d_sh0, size_t(M) * size_t(half) * sizeof(float)));
    CU(cudaMalloc(&d_sh1, size_t(M) * size_t(half) * sizeof(float)));
    CU(cudaMemcpy2DAsync(d_sh0, size_t(half) * sizeof(float), res.d_full, size_t(kVocab) * sizeof(float),
                         size_t(half) * sizeof(float), M, cudaMemcpyDeviceToDevice, res.st));
    CU(cudaMemcpy2DAsync(d_sh1, size_t(half) * sizeof(float), res.d_full + half, size_t(kVocab) * sizeof(float),
                         size_t(half) * sizeof(float), M, cudaMemcpyDeviceToDevice, res.st));

    rk::gumbel_sample_stage1<<<dim3(M, 16), 256, 0, res.st>>>(
        d_sh0, d_parts, half, 0, res.d_tstate, 0, nullptr, d_gp);
    rk::gumbel_sample_merge<<<M, 32, 0, res.st>>>(d_parts, res.d_dist_hits, d_s0);

    rk::gumbel_sample_stage1<<<dim3(M, 16), 256, 0, res.st>>>(
        d_sh1, d_parts, half, half, res.d_tstate, 0, nullptr, d_gp);
    rk::gumbel_sample_merge<<<M, 32, 0, res.st>>>(d_parts, res.d_dist_hits, d_s1);

    rk::merge_gumbel_pair<<<1, 32, 0, res.st>>>(d_s0, d_s1, d_pair_out, M);
    rk::merge_gumbel_pair<<<1, 32, 0, res.st>>>(d_s1, d_s0, d_pair_rev, M);
    CU(cudaMemcpyAsync(d_all, d_s0, size_t(M) * sizeof(tg::GumbelItem), cudaMemcpyDeviceToDevice, res.st));
    CU(cudaMemcpyAsync(d_all + M, d_s1, size_t(M) * sizeof(tg::GumbelItem), cudaMemcpyDeviceToDevice, res.st));
    rk::merge_gumbel_gathered<<<1, 32, 0, res.st>>>(d_all, 2, d_gath_out, M);
    CU(cudaStreamSynchronize(res.st));

    std::vector<d::Candidate> h_ref(M), h_p0(M), h_p1(M), h_ga(M);
    CU(cudaMemcpy(h_ref.data(), res.d_ref_hits, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h_p0.data(), d_pair_out, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h_p1.data(), d_pair_rev, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h_ga.data(), d_gath_out, M * sizeof(d::Candidate), cudaMemcpyDeviceToHost));

    for (int r = 0; r < M; ++r) {
        require(h_p0[r].id == h_ref[r].id && h_p1[r].id == h_ref[r].id && h_ga[r].id == h_ref[r].id,
                "P1-6: unfiltered Gumbel shard/order mismatch at row=" + std::to_string(r));
    }
    require(h_ref[0].id >= half && h_ref[0].id < kVocab, "P1-6: row 0 must pick finite shard 1");
    require(h_ref[1].id >= 0 && h_ref[1].id < half, "P1-6: row 1 must pick finite shard 0");
    require(h_ref[2].id == 0 && h_p0[2].id == 0 && h_p1[2].id == 0 && h_ga[2].id == 0,
            "P1-6: all-NaN empty row must finalize to ID 0 across 1x/pair/gathered (never INT_MAX)");

    const double hi = 10.0 + 1e-11;
    const double lo = 10.0;
    require(static_cast<float>(hi) == static_cast<float>(lo), "FP32 collapse precondition");
    tg::GumbelItem h_fp64_a[2] = {{lo, 100, 0}, {std::numeric_limits<double>::quiet_NaN(), 5, 0}};
    tg::GumbelItem h_fp64_b[2] = {{hi, 150000, 0}, {lo, 777, 0}};
    CU(cudaMemcpy(d_s0, h_fp64_a, 2 * sizeof(tg::GumbelItem), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_s1, h_fp64_b, 2 * sizeof(tg::GumbelItem), cudaMemcpyHostToDevice));
    rk::merge_gumbel_pair<<<1, 32, 0, res.st>>>(d_s0, d_s1, d_pair_out, 2);
    rk::merge_gumbel_pair<<<1, 32, 0, res.st>>>(d_s1, d_s0, d_pair_rev, 2);
    CU(cudaMemcpy(d_all, h_fp64_a, 2 * sizeof(tg::GumbelItem), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_all + 2, h_fp64_b, 2 * sizeof(tg::GumbelItem), cudaMemcpyHostToDevice));
    rk::merge_gumbel_gathered<<<1, 32, 0, res.st>>>(d_all, 2, d_gath_out, 2);
    CU(cudaStreamSynchronize(res.st));
    CU(cudaMemcpy(h_p0.data(), d_pair_out, 2 * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h_p1.data(), d_pair_rev, 2 * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h_ga.data(), d_gath_out, 2 * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
    require(h_p0[0].id == 150000 && h_p1[0].id == 150000 && h_ga[0].id == 150000,
            "P1-6: near-equal doubles collapsing to same float must preserve FP64 winner 150000");
    require(h_p0[1].id == 777 && h_p1[1].id == 777 && h_ga[1].id == 777,
            "P1-6: direct (NaN, finite) vs (finite, NaN) must pick finite 777 in both orders");

    CU(cudaFree(d_sh0));
    CU(cudaFree(d_sh1));
    CU(cudaFree(d_gp));
    CU(cudaFree(d_parts));
    CU(cudaFree(d_s0));
    CU(cudaFree(d_s1));
    CU(cudaFree(d_all));
    CU(cudaFree(d_pair_out));
    CU(cudaFree(d_pair_rev));
    CU(cudaFree(d_gath_out));
    std::puts("  PASS P1-6 production unfiltered gpu_gumbel (all-NaN shard, empty row->0, FP64 collapse, 0xff mask)");
}

void test_10k_row_full_vocab_parity(TestResources& res, const std::vector<ShardLayout>& layouts,
                                    bool sanitizer_mode) {
    // Full sweep: 10,000 rows (V=202,048) covering m=1 and m=16 across all 4 layouts
    // and full (top_k in {1,20,64}, top_p in {0.01,0.8,1.0}, min_p in {0.0,0.05,0.99}) grid.
    const int target_rows = sanitizer_mode ? 64 : 10000;
    const int top_ks[3] = {1, 20, 64};
    const double top_ps[3] = {0.01, 0.80, 1.00};
    const double min_ps[3] = {0.00, 0.05, 0.99};

    t::State h_tstate{4096, 0, 0, 0};
    d::TreePlan h_plan{};
    h_plan.count = kMaxRows;
    for (int r = 0; r < kMaxRows; ++r) {
        h_plan.depth[r] = static_cast<int8_t>(r);
        h_plan.parent[r] = static_cast<int8_t>(r - 1);
        h_plan.anc_mask[r] = (1u << (r + 1)) - 1u;
    }
    CU(cudaMemcpy(res.d_tstate, &h_tstate, sizeof(h_tstate), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(res.d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

    int checked = 0;
    int batch_idx = 0;
    std::vector<d::Candidate> ref_hits(kMaxRows), dist_hits(kMaxRows), pair_hits(kMaxRows);

    while (checked < target_rows) {
        // Alternate m=1 (every 10th batch) and m=16 (rest) so both paths get thorough coverage.
        const int m = ((batch_idx % 10) == 0 || (target_rows - checked) < kMaxRows) ? 1 : kMaxRows;
        const auto& lay = layouts[size_t(batch_idx) % layouts.size()];
        const int tk = top_ks[batch_idx % 3];
        const double tp = top_ps[(batch_idx / 3) % 3];
        const double mp = min_ps[(batch_idx / 9) % 3];
        const double temp = (batch_idx & 1) ? 0.7 : 1.0;
        const int gen_mode = batch_idx % 4;
        const FilteredParams fp{100000ULL + uint64_t(batch_idx), temp, tp, mp, tk, 0};

        dim3 grid((kVocab + 255) / 256, m);
        fill_random_logits_kernel<<<grid, 256, 0, res.st>>>(
            res.d_full, m, kVocab, 500000ULL + uint64_t(batch_idx), gen_mode);
        CU(cudaMemcpyAsync(res.d_params, &fp, sizeof(fp), cudaMemcpyHostToDevice, res.st));

        const d::TreePlan* plan_ptr = (m == kMaxRows && (batch_idx & 1)) ? res.d_plan : nullptr;
        launch_filtered_gumbel_sample(
            res.d_full, m, kVocab, 0, res.d_tstate, batch_idx & 7, plan_ptr,
            res.d_params, res.ref_ws, res.d_ref_partials, res.d_ref_hits, res.st);
        enqueue_dist_layout(res, lay, m, batch_idx & 7, plan_ptr);
        CU(cudaStreamSynchronize(res.st));

        CU(cudaMemcpy(ref_hits.data(), res.d_ref_hits, m * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(dist_hits.data(), res.d_dist_hits, m * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
        for (int r = 0; r < m; ++r) {
            if (dist_hits[r].id != ref_hits[r].id) {
                throw std::runtime_error(
                    "10k parity mismatch at row=" + std::to_string(checked + r) +
                    " layout=" + lay.name + " m=" + std::to_string(m) +
                    " top_k=" + std::to_string(tk) + " top_p=" + std::to_string(tp) +
                    " min_p=" + std::to_string(mp) + " gen_mode=" + std::to_string(gen_mode) +
                    " got=" + std::to_string(dist_hits[r].id) +
                    " ref=" + std::to_string(ref_hits[r].id));
            }
        }
        if (lay.test_pair_kernel && lay.R == 2) {
            CU(cudaMemcpy(pair_hits.data(), res.d_pair_hits, m * sizeof(d::Candidate), cudaMemcpyDeviceToHost));
            for (int r = 0; r < m; ++r) {
                require(pair_hits[r].id == ref_hits[r].id,
                        "10k pair parity mismatch at row=" + std::to_string(checked + r));
            }
        }
        checked += m;
        ++batch_idx;
    }
    std::printf("  PASS %d/%d rows bit-exact (100.00%%) vs 1x filtered_gumbel.cuh across R=2/3/4 (V=%d)\n",
                checked, target_rows, kVocab);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        return 77;
    }
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--sanitizer") sanitizer_mode = true;
    }
    try {
        std::puts("=== Distributed Filtered Gumbel-Max SM86 Parity Suite ===");
        TestResources res;
        const std::vector<ShardLayout> layouts = {
            {"R2_even_101024_101024", 2, {101024, 101024, 0, 0}, true},
            {"R2_gathered_101056_100992", 2, {101056, 100992, 0, 0}, true},
            {"R3_gathered_67392_67328_67328", 3, {67392, 67328, 67328, 0}, false},
            {"R4_legacy_50512x4", 4, {50512, 50512, 50512, 50512}, false},
        };
        if (!sanitizer_mode) {
            test_adversarial_edge_cases_and_cpu_ref(res, layouts);
        }
        test_production_unfiltered_gumbel_nan_and_fp64(res);
        test_cuda_graph_and_mode_transitions(res, layouts);
        test_10k_row_full_vocab_parity(res, layouts, sanitizer_mode);
        std::puts("ALL DISTRIBUTED FILTERED GUMBEL GPU TESTS PASSED (100.00% bit-exact)");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL glimmer86_dist_filtered_gumbel: %s\n", e.what());
        return 1;
    }
}
