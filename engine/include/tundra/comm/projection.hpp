// SPDX-License-Identifier: MIT
// Multi-card design inspired by QEngine f5d940ad (Copyright (c) 2026 Krzysztof Jagus, MIT, notices/QENGINE-BPX03-MIT.txt).
#pragma once
#include "exchange.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <array>
#include <cstdio>

namespace tundra::comm {
// Column-parallel dense and vocabulary projections. Each rank computes
// whole quantized rows, gathered in order with no reduced-precision sum.
// Prompt and draft readers still use the full table on the root.
struct Projection {
    struct Slice {
        Exchange link;
        int start{}, width{};
        void *weights{}, *input{};
        float* output{};
        ~Slice() {
            if (!weights && !input && !output) return;
            int old = 0;
            cudaGetDevice(&old);
            if (link.peer >= 0) cudaSetDevice(link.peer);
            if (weights) cudaFree(weights);
            if (input) cudaFree(input);
            if (output) cudaFree(output);
            cudaSetDevice(old);
        }
    };
    static constexpr int ranks = 2;
    std::array<Slice, ranks> part;
    int hidden{}, vocab{}, type{}, limit{};

    void init(int dim, int rows, int format, size_t row_bytes, int max_batch, const void* host,
              bool announce = false) {
        int available = 0, root = -1;
        check(cudaGetDeviceCount(&available));
        check(cudaGetDevice(&root));
        if (available != ranks || root != 0 || rows < ranks * 32)
            throw std::invalid_argument("mixed replica pair needs exactly two visible GPUs and logical GPU 0 as root");
        hidden = dim; vocab = rows; type = format; limit = max_batch;
        const char* force = std::getenv("STRATA_PEER_NO_P2P");
        const bool bounce = force && std::atoi(force) != 0;
        const size_t q = strata::kernels::native_q8_1_bytes(dim, max_batch);
        for (int r = 0; r < ranks; ++r) {
            auto& p = part[r];
            const int split = rows / 64 * 32;
            p.start = r ? split : 0;
            p.width = r ? rows - split : split;
            const size_t bytes = size_t(p.width) * max_batch * sizeof(float);
            if (r) p.link.init(r, q, bytes, bounce);
            Device current(r);
            check(cudaMalloc(&p.output, bytes));
            if (r) {
                check(cudaMalloc(&p.input, q));
                check(cudaMalloc(&p.weights, row_bytes * p.width));
                check(cudaMemcpy(p.weights, static_cast<const char*>(host) + row_bytes * p.start,
                                 row_bytes * p.width, cudaMemcpyHostToDevice));
            }
            if (announce)
                std::fprintf(stderr, "mixed replica vocabulary rank %d: rows [%d,%d), %s\n", r, p.start,
                             p.start + p.width, !r ? "local" : p.link.direct ? "P2P" : "pinned host");
        }
    }
    void run(const void* weights, const void* x, float* y, int count, cudaStream_t main) {
        if (count <= 0 || count > limit) throw std::invalid_argument("invalid TP row count");
        const size_t stride = size_t(vocab) * sizeof(float);
        const size_t bytes = strata::kernels::native_q8_1_bytes(hidden, count);
        for (int r = 1; r < ranks; ++r) {
            auto& p = part[r];
            p.link.submit(x, bytes, p.input, p.output, p.width * sizeof(float), y + p.start, stride, count, main,
                [&](cudaStream_t s) {
                    strata::kernels::native_mmvq(type, p.weights, p.input, p.output, hidden, p.width, count, s);
                });
        }
        auto& local = part[0];
        strata::kernels::native_mmvq(type, weights, x, count == 1 ? y : local.output, hidden, local.width, count, main);
        const size_t width = size_t(local.width) * sizeof(float);
        if (count != 1) check(cudaMemcpy2DAsync(y, stride, local.output, width, width, count, cudaMemcpyDeviceToDevice, main));
        for (int r = 1; r < ranks; ++r) {
            auto& p = part[r];
            p.link.join(y + p.start, stride, p.width * sizeof(float), count, main);
        }
    }
};
} // namespace tundra::comm
