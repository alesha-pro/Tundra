// SPDX-License-Identifier: MIT
// Per-link transport inspired by QEngine f5d940ad (Copyright (c) 2026 Krzysztof Jagus, MIT, notices/QENGINE-BPX03-MIT.txt).
#pragma once
#include "strata/core/p2p_safe.hpp"
#include <cuda_runtime.h>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace tundra::comm {
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("tensor exchange: ") + cudaGetErrorString(e));
}

struct Device {
    int saved;
    explicit Device(int dev) { check(cudaGetDevice(&saved)); check(cudaSetDevice(dev)); }
    ~Device() { cudaSetDevice(saved); }
    Device(const Device&) = delete;
};

inline bool enable(int from, int to) {
    Device current(from);
    int ok = 0;
    check(cudaDeviceCanAccessPeer(&ok, from, to));
    if (!ok) return false;
    const auto status = cudaDeviceEnablePeerAccess(to, 0);
    if (status == cudaSuccess) return true;
    (void)cudaGetLastError();
    if (status == cudaErrorPeerAccessAlreadyEnabled) return true;
    if (status == cudaErrorPeerAccessUnsupported || status == cudaErrorTooManyPeers) return false;
    check(status);
    return false;
}

// The root and its peer each own a stream. Both paths join before the next
// exchange can reuse the same bounce buffers, including CUDA graph replay.
struct Exchange {
    int root = -1, peer = -1;
    bool direct = false;
    cudaStream_t stream{};
    cudaEvent_t ready{}, done{};
    void *in_host{}, *out_host{};
    size_t in_cap{}, out_cap{};
    Exchange() = default;
    Exchange(const Exchange&) = delete;
    ~Exchange() {
        if (root < 0) return;
        int old = root;
        cudaGetDevice(&old);
        cudaSetDevice(peer);
        if (stream) cudaStreamSynchronize(stream);
        if (done) cudaEventDestroy(done);
        if (stream) cudaStreamDestroy(stream);
        cudaSetDevice(root);
        if (ready) cudaEventDestroy(ready);
        if (in_host) cudaFreeHost(in_host);
        if (out_host) cudaFreeHost(out_host);
        cudaSetDevice(old);
    }
    void init(int rank, size_t in, size_t out, bool host) {
        check(cudaGetDevice(&root));
        peer = rank;
        in_cap = in;
        out_cap = out;
        direct = !host && strata::core::p2p_topology_safe(root, peer) &&
                 enable(root, peer) && enable(peer, root);
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        if (!direct) {
            check(cudaHostAlloc(&in_host, in, cudaHostAllocPortable));
            check(cudaHostAlloc(&out_host, out, cudaHostAllocPortable));
        }
        Device current(peer);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    template<class Fn>
    void submit(const void* x, size_t bytes, void* dx, void* dy, size_t result,
                void* dst, size_t stride, size_t rows, cudaStream_t main, Fn run) {
        if (!rows || bytes > in_cap || result > out_cap / rows || stride < result)
            throw std::invalid_argument("tensor exchange exceeds its buffers");
        if (!direct) check(cudaMemcpyAsync(in_host, x, bytes, cudaMemcpyDeviceToHost, main));
        check(cudaEventRecord(ready, main));
        Device current(peer);
        check(cudaStreamWaitEvent(stream, ready, 0));
        // cudaMemcpyPeerAsync is not capturable on CUDA 12.8. Both
        // directions have peer access, so use the ordinary UVA copy node.
        if (direct) check(cudaMemcpyAsync(dx, x, bytes, cudaMemcpyDeviceToDevice, stream));
        else check(cudaMemcpyAsync(dx, in_host, bytes, cudaMemcpyHostToDevice, stream));
        run(stream);
        if (direct) {
            for (size_t t = 0; t < rows; ++t)
                check(cudaMemcpyAsync(static_cast<char*>(dst) + t * stride,
                                      static_cast<char*>(dy) + t * result, result, cudaMemcpyDeviceToDevice, stream));
        } else check(cudaMemcpyAsync(out_host, dy, result * rows, cudaMemcpyDeviceToHost, stream));
        check(cudaEventRecord(done, stream));
    }
    void join(void* dst, size_t stride, size_t result, size_t rows, cudaStream_t main) {
        check(cudaStreamWaitEvent(main, done, 0));
        if (!direct) check(cudaMemcpy2DAsync(dst, stride, out_host, result, result, rows, cudaMemcpyHostToDevice, main));
    }
};
} // namespace tundra::comm
