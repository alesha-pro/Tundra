// SPDX-License-Identifier: MIT
// Shared pipelined multi-GPU chunk hand-off & balanced chunk planner helpers for strata-dsv41.
#pragma once

#include "ds4_kernels.cuh"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <thread>
#include <vector>

namespace strata::ds4 {

inline constexpr const char* kPeerFailed = "peer device failed during chunk hand-off";

// Host-side spin/sleep wait until (*flag - seq) >= 0, returning false early if *abort becomes true.
inline bool ds4_host_wait_at_least(const unsigned* flag, unsigned seq, const std::atomic<bool>* abort = nullptr) {
    for (int spin = 0; (int) (*(volatile const unsigned*) flag - seq) < 0; ++spin) {
        if (abort != nullptr && abort->load(std::memory_order_acquire)) return false;
        if (spin < 1000) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return true;
}

struct HandPipeBufs {
    void* h = nullptr;
    void* pre = nullptr;
    void* topk = nullptr;
    void* cand = nullptr;
    size_t hr = 0;
    size_t pr = 0;
    size_t kr = 0;
    size_t cr = 0;
};

// 4-segment D2H pipelined hand-off from sender GPU to pinned host staging buffer.
// Optional fail_seg (0..3) injects a mid-segment copy failure for unit tests; production always passes -1.
inline bool ds4_hand_pipe_tx(uint8_t* hbase, unsigned* hand_flag, unsigned win, const HandPipeBufs& b, int T,
                             cudaStream_t s, std::string& err, int fail_seg = -1) {
    const size_t nh = (size_t) T * b.hr;
    const size_t np = (size_t) T * b.pr;
    const size_t nk_b = (size_t) T * b.kr;
    for (int seg = 0; seg < 4; ++seg) {
        if (seg == fail_seg) {
            err = "injected D2H copy failure at segment " + std::to_string(seg);
            return false;
        }
        const int s0 = (int) ((int64_t) seg * T / 4);
        const int s1 = (int) ((int64_t) (seg + 1) * T / 4);
        const int sn = s1 - s0;
        if (sn > 0) {
            cudaError_t rc = cudaMemcpyAsync(hbase + (size_t) s0 * b.hr, (const uint8_t*) b.h + (size_t) s0 * b.hr,
                                             (size_t) sn * b.hr, cudaMemcpyDeviceToHost, s);
            if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(D2H h): ") + cudaGetErrorString(rc); return false; }
            rc = cudaMemcpyAsync(hbase + nh + (size_t) s0 * b.pr, (const uint8_t*) b.pre + (size_t) s0 * b.pr,
                                 (size_t) sn * b.pr, cudaMemcpyDeviceToHost, s);
            if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(D2H pre): ") + cudaGetErrorString(rc); return false; }
            rc = cudaMemcpyAsync(hbase + nh + np + (size_t) s0 * b.kr, (const uint8_t*) b.topk + (size_t) s0 * b.kr,
                                 (size_t) sn * b.kr, cudaMemcpyDeviceToHost, s);
            if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(D2H topk): ") + cudaGetErrorString(rc); return false; }
            rc = cudaMemcpyAsync(hbase + nh + np + nk_b + (size_t) s0 * b.cr,
                                 (const uint8_t*) b.cand + (size_t) s0 * b.cr, (size_t) sn * b.cr,
                                 cudaMemcpyDeviceToHost, s);
            if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(D2H cand): ") + cudaGetErrorString(rc); return false; }
        }
        set_flag(hand_flag + (size_t) seg * 32, win, s);
    }
    return true;
}

// 4-segment H2D pipelined hand-off from pinned host staging buffer to receiver GPU.
// Exits promptly if *abort becomes true (peer failure), preventing hangs.
// Optional fail_seg (0..3) injects a mid-segment copy failure for unit tests; production always passes -1.
inline bool ds4_hand_pipe_rx(const uint8_t* hbase, const unsigned* hand_flag, unsigned win, const HandPipeBufs& b,
                             int T, cudaStream_t s, const std::atomic<bool>* abort, std::string& err,
                             int fail_seg = -1) {
    const size_t nh = (size_t) T * b.hr;
    const size_t np = (size_t) T * b.pr;
    const size_t nk_b = (size_t) T * b.kr;
    for (int seg = 0; seg < 4; ++seg) {
        if (!ds4_host_wait_at_least(hand_flag + (size_t) seg * 32, win, abort)) {
            err = kPeerFailed;
            return false;
        }
        if (seg == fail_seg) {
            err = "injected H2D copy failure at segment " + std::to_string(seg);
            return false;
        }
        const int s0 = (int) ((int64_t) seg * T / 4);
        const int s1 = (int) ((int64_t) (seg + 1) * T / 4);
        const int sn = s1 - s0;
        if (sn <= 0) continue;
        cudaError_t rc = cudaMemcpyAsync((uint8_t*) b.h + (size_t) s0 * b.hr, hbase + (size_t) s0 * b.hr,
                                         (size_t) sn * b.hr, cudaMemcpyHostToDevice, s);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(H2D h): ") + cudaGetErrorString(rc); return false; }
        rc = cudaMemcpyAsync((uint8_t*) b.pre + (size_t) s0 * b.pr, hbase + nh + (size_t) s0 * b.pr,
                             (size_t) sn * b.pr, cudaMemcpyHostToDevice, s);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(H2D pre): ") + cudaGetErrorString(rc); return false; }
        rc = cudaMemcpyAsync((uint8_t*) b.topk + (size_t) s0 * b.kr, hbase + nh + np + (size_t) s0 * b.kr,
                             (size_t) sn * b.kr, cudaMemcpyHostToDevice, s);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(H2D topk): ") + cudaGetErrorString(rc); return false; }
        rc = cudaMemcpyAsync((uint8_t*) b.cand + (size_t) s0 * b.cr, hbase + nh + np + nk_b + (size_t) s0 * b.cr,
                             (size_t) sn * b.cr, cudaMemcpyHostToDevice, s);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(H2D cand): ") + cudaGetErrorString(rc); return false; }
    }
    return true;
}

struct ChunkPlan {
    std::vector<int> x0;
    std::vector<int> T;
    int per = 0;
    int yoco = -1;
    int cut_k = 0;
    int cut_r = 0;
};

// Balanced chunk partitioner (with optional DS4_CHUNK_RAMP and multi-GPU exact YOCO cut).
inline ChunkPlan ds4_plan_chunks(int n, int chunk, int ndevs, int yl, int skip_rows, bool ramp_on) {
    ChunkPlan out;
    auto push_chunk = [&](int x, int w) {
        out.x0.push_back(x);
        out.T.push_back(w);
        out.per = std::max(out.per, w);
    };
    auto part_range = [&](int a0, int a1) {
        if (a1 <= a0) return;
        const int nc_r = (a1 - a0 + chunk - 1) / chunk;
        const int w = (a1 - a0 + nc_r - 1) / nc_r;
        for (int x = a0; x < a1; x += w) push_chunk(x, std::min(w, a1 - x));
    };
    auto part_with_ramp = [&](int a0, int a1) {
        const int len = a1 - a0;
        if (ramp_on && ndevs >= 2 && chunk >= 4096 && len > 2 * chunk) {
            const int w0 = std::max(1024, (chunk / 4) / 64 * 64);
            const int w1 = std::max(1024, (3 * chunk / 4) / 64 * 64);
            if (w0 + w1 < len) {
                push_chunk(a0, w0);
                push_chunk(a0 + w0, w1);
                part_range(a0 + w0 + w1, a1);
                return;
            }
        }
        part_range(a0, a1);
    };
    if (ndevs > 1 && skip_rows > 0) {
        part_with_ramp(0, skip_rows);
        out.yoco = yl;
        out.cut_k = (int) out.T.size();
        out.cut_r = 0;
        part_range(skip_rows, n);
    } else {
        part_with_ramp(0, n);
        if (skip_rows > 0) {
            out.yoco = yl;
            int acc = 0, ck = 0;
            while (ck < (int) out.T.size() && acc + out.T[(size_t) ck] <= skip_rows) {
                acc += out.T[(size_t) ck];
                ++ck;
            }
            out.cut_k = ck;
            out.cut_r = skip_rows - acc;
        }
    }
    return out;
}

}  // namespace strata::ds4
