// SPDX-License-Identifier: MIT
// Build with nvcc -std=c++17 -arch=sm_86 -Iengine/include. Run on 2-4 GPUs.
#include "tundra/comm/exchange.hpp"
#include <array>
#include <cstdio>

using namespace tundra::comm;
__global__ void offset(const int* in, int* out, int rank) {
    out[threadIdx.x] = in[threadIdx.x] + rank;
}

static void exercise(int n, bool host) {
    constexpr int count = 64, rows = 2, width = count / rows;
    constexpr size_t bytes = count * sizeof(int);
    cudaStream_t main;
    check(cudaStreamCreateWithFlags(&main, cudaStreamNonBlocking));
    int *x = nullptr, *y = nullptr;
    check(cudaMalloc(&x, bytes));
    check(cudaMalloc(&y, bytes * n));
    std::array<Exchange, 4> links;
    std::array<int*, 4> in{}, out{};
    for (int r = 1; r < n; ++r) {
        links[r].init(r, bytes, bytes, host);
        std::printf("0:%d %s\n", r, links[r].direct ? "P2P" : "host");
        Device current(r);
        check(cudaMalloc(&in[r], bytes));
        check(cudaMalloc(&out[r], bytes));
    }
    check(cudaStreamBeginCapture(main, cudaStreamCaptureModeThreadLocal));
    for (int r = 1; r < n; ++r)
        links[r].submit(x, bytes, in[r], out[r], bytes / rows, y + r * width, n * bytes / rows, rows, main,
                        [&](cudaStream_t s) { offset<<<1, count, 0, s>>>(in[r], out[r], r); });
    for (int r = 1; r < n; ++r)
        links[r].join(y + r * width, n * bytes / rows, bytes / rows, rows, main);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamEndCapture(main, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int pass = 0; pass < 8; ++pass) {
        int source[count], result[4 * count];
        for (int i = 0; i < count; ++i) source[i] = pass * count + i;
        check(cudaMemcpyAsync(x, source, bytes, cudaMemcpyHostToDevice, main));
        check(cudaGraphLaunch(exec, main));
        check(cudaMemcpyAsync(result, y, bytes * n, cudaMemcpyDeviceToHost, main));
        check(cudaStreamSynchronize(main));
        for (int r = 1; r < n; ++r)
            for (int i = 0; i < count; ++i)
                if (result[(i / width * n + r) * width + i % width] != source[i] + r)
                    throw std::runtime_error("incorrect graph result");
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(main));
    check(cudaFree(x));
    check(cudaFree(y));
    for (int r = 1; r < n; ++r) {
        Device current(r);
        check(cudaFree(in[r]));
        check(cudaFree(out[r]));
    }
}

int main() {
    int n = 0;
    check(cudaGetDeviceCount(&n));
    if (n < 2 || n > 4) return 2;
    check(cudaSetDevice(0));
    exercise(n, false);
    exercise(n, true);
    std::puts("exchange graph replay passed");
}
