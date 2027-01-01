// SPDX-License-Identifier: MIT
// GPU parity and CUDA Graph unit test for glimmer::sampling::launch_filtered_gumbel_sample.
#include "glimmer/draft/dflash_engine.hpp"
#include "glimmer/kernels/filtered_gumbel.cuh"
#include "glimmer/target/target_engine.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace glimmer;
using namespace glimmer::sampling;
namespace d = glimmer::draft;
namespace t = glimmer::target;

void ck(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        throw std::runtime_error("CUDA error at line " + std::to_string(line) + ": " + cudaGetErrorString(rc));
    }
}
#define CU(x) ck((x), __LINE__)

void test_gpu_parity_and_graph() {
    constexpr int V = 202048;
    constexpr int M = 16;

    float* d_logits = nullptr;
    t::State* d_tstate = nullptr;
    d::TreePlan* d_plan = nullptr;
    FilteredParams* d_params = nullptr;
    GumbelHit* d_partials = nullptr;
    d::Candidate* d_hits = nullptr;
    FilteredWorkspace ws{};

    CU(cudaMalloc(&d_logits, size_t(M) * V * sizeof(float)));
    CU(cudaMalloc(&d_tstate, sizeof(t::State)));
    CU(cudaMalloc(&d_plan, sizeof(d::TreePlan)));
    CU(cudaMalloc(&d_params, sizeof(FilteredParams)));
    CU(cudaMalloc(&d_partials, size_t(M) * kParts * sizeof(GumbelHit)));
    CU(cudaMalloc(&d_hits, size_t(M) * sizeof(d::Candidate)));
    CU(cudaMalloc(&ws.states, size_t(M) * sizeof(FilteredRowState)));
    CU(cudaMalloc(&ws.cnt_hist, size_t(M) * kRadixBins11 * sizeof(uint32_t)));
    CU(cudaMalloc(&ws.mass_hist, size_t(M) * kRadixBins11 * sizeof(unsigned long long)));
    CU(cudaMemset(ws.states, 0, size_t(M) * sizeof(FilteredRowState)));
    CU(cudaMemset(ws.cnt_hist, 0, size_t(M) * kRadixBins11 * sizeof(uint32_t)));
    CU(cudaMemset(ws.mass_hist, 0, size_t(M) * kRadixBins11 * sizeof(unsigned long long)));

    cudaStream_t st = nullptr;
    CU(cudaStreamCreate(&st));

    // Capture once into a CUDA Graph and replay across diverse filter parameter sets
    // to verify self-cleaning histogram invariants and graph safety.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_filtered_gumbel_sample(
        d_logits, M, V, 0, d_tstate, 0, d_plan, d_params, ws, d_partials, d_hits, st);
    CU(cudaStreamEndCapture(st, &graph));
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::mt19937 rng(20261231u);
    std::normal_distribution<float> dist(0.0f, 18.0f);
    std::vector<float> h_logits(size_t(M) * V);
    std::vector<float> h_soft(V);
    std::vector<d::Candidate> h_hits(M);

    t::State h_tstate{512, 0, 0, 0};
    CU(cudaMemcpy(d_tstate, &h_tstate, sizeof(h_tstate), cudaMemcpyHostToDevice));

    d::TreePlan h_plan{};
    h_plan.count = M;
    for (int r = 0; r < M; ++r) {
        h_plan.depth[r] = static_cast<int8_t>(r / 2);
        h_plan.parent[r] = static_cast<int8_t>(r == 0 ? -1 : (r - 1) / 2);
        h_plan.anc_mask[r] = (r == 0) ? 1u : (h_plan.anc_mask[h_plan.parent[r]] | (1u << r));
    }
    CU(cudaMemcpy(d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

    const std::vector<FilteredParams> cases = {
        {1001ULL, 1.0, 0.95, 0.0, 64, 0},     // Meta official default
        {1002ULL, 0.8, 0.95, 0.05, 0, 0},     // pure nucleus + min_p
        {1003ULL, 0.7, 1.0, 0.05, 0, 0},      // min_p only
        {1004ULL, 1.0, 1.0, 0.0, 40, 0},      // top_k only
        {1005ULL, 0.6, 0.85, 0.02, 20, 0},    // all three active
        {1006ULL, 1.2, 0.90, 0.0, 256, 0},    // larger top_k + top_p
        {1007ULL, 1.0, 0.50, 0.0, 0, 0},      // adversarial all-tied + plateau rows
        {1008ULL, 1.0, 1.0, 0.0, 1, 0},       // top_k = 1
        {1009ULL, 1.0, 1.0, 1.0, 0, 0},       // min_p = 1.0
        {1010ULL, 1e-4, 0.95, 0.0, 0, 0},     // very low temp (sharp peak)
        {1011ULL, 1.0, 1e-9, 0.0, 0, 0},      // tiny top_p
        {1012ULL, 1.0, 0.99999999, 0.0, 0, 0},// near-1 top_p
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        for (int r = 0; r < M; ++r) {
            float* row = h_logits.data() + size_t(r) * V;
            if (ci == 6 && r == 0) {
                std::fill(row, row + V, 0.0f);
            } else if (ci == 6 && r == 1) {
                for (int i = 0; i < V; ++i) row[i] = float((i % 7) - 3) * 10.0f;
            } else if (ci == 6 && r == 2) {
                std::fill(row, row + V, std::numeric_limits<float>::quiet_NaN());
            } else {
                for (int i = 0; i < V; ++i) row[i] = dist(rng);
            }
        }
        CU(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_params, &cases[ci], sizeof(FilteredParams), cudaMemcpyHostToDevice));
        CU(cudaGraphLaunch(exec, st));
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(h_hits.data(), d_hits, size_t(M) * sizeof(d::Candidate), cudaMemcpyDeviceToHost));

        for (int r = 0; r < M; ++r) {
            const float* row = h_logits.data() + size_t(r) * V;
            for (int i = 0; i < V; ++i) h_soft[i] = softcap_raw_host(row[i]);
            const uint64_t abs_pos = uint64_t(h_tstate.pos + int(h_plan.depth[r]));
            const int expected = filtered_gumbel_cpu_ref_softcapped(h_soft.data(), V, abs_pos, cases[ci]);
            if (h_hits[r].id != expected) {
                throw std::runtime_error("GPU/CPU mismatch case=" + std::to_string(ci) +
                                         " row=" + std::to_string(r) +
                                         " gpu=" + std::to_string(h_hits[r].id) +
                                         " cpu=" + std::to_string(expected));
            }
        }
    }

    CU(cudaGraphExecDestroy(exec));
    CU(cudaGraphDestroy(graph));
    CU(cudaStreamDestroy(st));
    CU(cudaFree(ws.mass_hist));
    CU(cudaFree(ws.cnt_hist));
    CU(cudaFree(ws.states));
    CU(cudaFree(d_hits));
    CU(cudaFree(d_partials));
    CU(cudaFree(d_params));
    CU(cudaFree(d_plan));
    CU(cudaFree(d_tstate));
    CU(cudaFree(d_logits));
}
}  // namespace

int main() try {
    test_gpu_parity_and_graph();
    std::cout << "PASS glimmer86_filtered_gumbel_gpu\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL glimmer86_filtered_gumbel_gpu: " << e.what() << "\n";
    return 1;
}
