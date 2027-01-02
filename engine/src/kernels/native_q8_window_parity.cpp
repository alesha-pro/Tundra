// SPDX-License-Identifier: MIT
// Check that activation storage and quantization use the caller's full window.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

int main() {
    namespace k = strata::kernels;
    constexpr int dim = 2048, cols = k::kWindowMaxT;
    const size_t stride = k::native_q8_1_bytes(dim);
    const size_t bytes = k::native_q8_1_bytes(dim, cols);
    if (bytes != cols * stride || k::native_q8_1_il_bytes(dim, cols) < k::native_q8_1_il_bytes(dim, 8))
        return 1;

    std::vector<float> input(dim * cols * 2);
    for (size_t i = 0; i < input.size(); ++i) input[i] = (int(i % 257) - 128) / 64.f;
    float* gate = nullptr;
    unsigned char* data = nullptr;
    cudaStream_t stream{};
    check(cudaStreamCreate(&stream));
    check(cudaMalloc(&gate, input.size() * sizeof(float)));
    check(cudaMalloc(&data, 2 * bytes));
    check(cudaMemcpy(gate, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    const float* up = gate + dim * cols;
    std::vector<unsigned char> result(bytes), reference(bytes);
    bool match = true;
    for (bool swiglu : {false, true}) {
        auto quantize = [&](int first, int count, unsigned char* dst) {
            if (swiglu) k::native_swiglu_quantize_q8_1(gate + dim * first, up + dim * first, dst, dim, count, stream);
            else k::native_quantize_q8_1(gate + dim * first, dst, dim, count, stream);
        };
        check(cudaMemsetAsync(data, 0xaa, bytes, stream));
        check(cudaMemsetAsync(data + bytes, 0x55, bytes, stream));
        quantize(0, cols, data);
        for (int i = 0; i < cols; ++i) quantize(i, 1, data + bytes + i * stride);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(reference.data(), data + bytes, bytes, cudaMemcpyDeviceToHost));
        std::printf("columns=%d bytes=%zu swiglu=%d match=%d\n", cols, bytes, int(swiglu), int(result == reference));
        match &= result == reference;
    }
    check(cudaFree(data));
    check(cudaFree(gate));
    check(cudaStreamDestroy(stream));
    return match ? 0 : 1;
}
