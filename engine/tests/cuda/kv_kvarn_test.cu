// SPDX-License-Identifier: MIT
#include "strata/core/kv_kvarn.hpp"

#include <cstdio>
#include <vector>

using namespace strata::core;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (false)
#define CUDA(x) do { auto err = (x); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err)); return 1; } } while (false)

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !devices)) return 77;
    CUDA(status);
    float* input;
    uint8_t* packed;
    CUDA(cudaMalloc(&input, 128 * 256 * sizeof(float)));
    CUDA(cudaMalloc(&packed, kvarn_tile_bytes(256, 8)));
    CHECK(kvarn_detail::rtn(0.5f, 7) == 0 && kvarn_detail::rtn(1.5f, 7) == 2);
    CHECK(kvarn_detail::rtn(2.5f, 7) == 2 && kvarn_detail::rtn(3.5f, 7) == 4);
    for (int dim : {128, 256}) {
        std::vector<float> x(128 * dim), y(x.size());
        for (int fixture = 0; fixture < 5; ++fixture) {
            unsigned seed = 123;
            for (int i = 0; i < 128*dim; ++i) {
                seed = 1664525u * seed + 1013904223u;
                const float value = float(int(seed >> 16) - 32768) / 16384;
                switch (fixture) {
                case 0: x[i] = 0; break;
                case 1: x[i] = float(i / dim - 64) / 32; break;
                case 2: x[i] = i % 1453 == 0 ? 4096.f : value; break;
                // Equal impulses at 1 and 2 yield {-a, 0, +a} after WHT.
                // The zero channels sit halfway between the two center codes.
                case 3: x[i] = (i % 128 == 1 || i % 128 == 2) ? 1.f : 0.f; break;
                default: x[i] = value;
                }
            }
            CUDA(cudaMemcpy(input, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice));
            for (int iters : {8, 16}) {
                double last_mse = 100, last_cos = -1;
                for (int bits = 2; bits <= 8; ++bits) {
                    CHECK(kvarn_slice_bytes(bits) == 768 + 2048*bits);
                    const int bytes = kvarn_tile_bytes(dim, bits);
                    CHECK(bytes == dim / 128 * kvarn_slice_bytes(bits));
                    std::vector<uint8_t> cpu(bytes), gpu(bytes);
                    CHECK(kv_kvarn_encode_tile_cpu(x.data(), cpu.data(), dim, bits, iters));
                    if (fixture == 3) {
                        // First four codes are max, midpoint-even, midpoint-even, 0.
                        const int mid = 1 << (bits-1);
                        const unsigned expected = (2*mid-1) | (mid << bits) | (mid << (2*bits));
                        for (int i = 0; i < bits/2; ++i)
                            CHECK(cpu[kKvarnHeaderBytes+i] == uint8_t(expected >> (8*i)));
                    }
                    CUDA(cudaMemset(packed, 0xa5, bytes));
                    CUDA(kv_kvarn_encode_slices_cuda(input, packed, dim, bits, iters));
                    CUDA(cudaMemcpy(gpu.data(), packed, bytes, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < bytes; ++i) {
                        if (cpu[i] == gpu[i]) continue;
                        std::fprintf(stderr, "D%d fixture=%d iters=%d bits=%d byte=%d CPU=%u GPU=%u\n",
                                     dim, fixture, iters, bits, i, unsigned(cpu[i]), unsigned(gpu[i]));
                        return 1;
                    }
                    CHECK(kv_kvarn_decode_tile_cpu(gpu.data(), y.data(), dim, bits));
                    double error = 0, xx = 0, yy = 0, xy = 0;
                    for (size_t i = 0; i < x.size(); ++i) {
                        const double a = x[i], b = y[i];
                        error += (a-b)*(a-b);
                        xx += a*a;
                        yy += b*b;
                        xy += a*b;
                    }
                    CHECK(std::isfinite(error));
                    if (fixture == 0) CHECK(error == 0);
                    if (fixture != 4) continue;
                    const double mse = error / x.size(), cosine = xy / std::sqrt(xx*yy);
                    std::printf("D%d iters=%d bits=%d mse=%.8f cosine=%.8f\n", dim, iters, bits, mse, cosine);
                    CHECK(mse < last_mse && cosine > last_cos);
                    last_mse = mse;
                    last_cos = cosine;
                    if (bits == 8) CHECK(mse < 0.001 && cosine > 0.999);
                }
            }
        }
    }
    CUDA(cudaFree(input));
    CUDA(cudaFree(packed));
    std::puts("140 CPU/CUDA byte comparisons passed");
    return 0;
}
