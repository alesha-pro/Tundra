// SPDX-License-Identifier: MIT
// Unit and 2-GPU failure-injection tests for DS4_HAND_PIPE and balanced chunk scheduling.
#include "ds4_hand_pipe.cuh"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <string>
#include <thread>
#include <vector>

using namespace strata::ds4;

namespace {

#define CHECK_CUDA(call) do {                                                        \
    cudaError_t _rc = (call);                                                        \
    if (_rc != cudaSuccess) {                                                        \
        std::fprintf(stderr, "FAIL %s:%d CUDA: %s\n", __FILE__, __LINE__,            \
                     cudaGetErrorString(_rc));                                       \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

#define CHECK(cond, msg) do {                                                        \
    if (!(cond)) {                                                                   \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

void test_chunk_planner() {
    // 1027 rows at limit 512 -> balanced 343 / 343 / 341
    {
        auto p = ds4_plan_chunks(1027, 512, 2, -1, 0, false);
        CHECK((p.T == std::vector<int>{343, 343, 341}), "1027@512 must be 343/343/341");
        CHECK(p.yoco == -1, "no yoco");
    }
    // 766 rows at limit 256 -> balanced 256 / 256 / 254 (crosses >=256 pipelined and <256 whole-chunk)
    {
        auto p = ds4_plan_chunks(766, 256, 2, -1, 0, false);
        CHECK((p.T == std::vector<int>{256, 256, 254}), "766@256 must be 256/256/254");
    }
    // 16896 rows at limit 8192 without skip -> 5632 / 5632 / 5632
    {
        auto p = ds4_plan_chunks(16896, 8192, 4, -1, 0, false);
        CHECK((p.T == std::vector<int>{5632, 5632, 5632}), "16896@8192 must be 5632x3");
    }
    // Multi-GPU YOCO skipped-to-live transition: 16896 rows, skip 12800 -> [0,12800) split, then [12800,16896) live
    {
        auto p = ds4_plan_chunks(16896, 8192, 4, 20, 12800, false);
        CHECK((p.T == std::vector<int>{6400, 6400, 4096}), "16896@8192 skip=12800 must be 6400/6400/4096");
        CHECK(p.yoco == 20 && p.cut_k == 2 && p.cut_r == 0, "multi-GPU YOCO cut_k=2 cut_r=0");
    }
    // DS4_CHUNK_RAMP on 24576@8192 (len > 2*chunk): w0=2048, w1=6144, rest=16384 -> 8192/8192
    {
        auto p = ds4_plan_chunks(24576, 8192, 4, -1, 0, true);
        CHECK((p.T == std::vector<int>{2048, 6144, 8192, 8192}), "24576@8192 ramp must be 2048/6144/8192/8192");
    }
    std::printf("PASS: test_chunk_planner\n");
}

struct DevBufs {
    uint8_t* h = nullptr;
    uint8_t* pre = nullptr;
    uint8_t* topk = nullptr;
    uint8_t* cand = nullptr;
};

void alloc_dev(int dev, int max_T, const HandPipeBufs& spec, DevBufs& d) {
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMalloc(&d.h, (size_t) max_T * spec.hr));
    CHECK_CUDA(cudaMalloc(&d.pre, (size_t) max_T * spec.pr));
    CHECK_CUDA(cudaMalloc(&d.topk, (size_t) max_T * spec.kr));
    CHECK_CUDA(cudaMalloc(&d.cand, (size_t) max_T * spec.cr));
}

void free_dev(int dev, DevBufs& d) {
    CHECK_CUDA(cudaSetDevice(dev));
    cudaFree(d.h);
    cudaFree(d.pre);
    cudaFree(d.topk);
    cudaFree(d.cand);
}

void test_2gpu_happy_path(const HandPipeBufs& spec) {
    const std::vector<int> sizes = {256, 257, 343, 341, 254};  // 5 chunks across 2 slots (tests ACK & reuse)
    const int max_T = 343;
    const size_t row_bytes = spec.hr + spec.pr + spec.kr + spec.cr;

    DevBufs d0{}, d1{};
    alloc_dev(0, max_T, spec, d0);
    alloc_dev(1, max_T, spec, d1);

    cudaStream_t s0{}, s1{};
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamCreate(&s0));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamCreate(&s1));

    uint8_t* hand[2] = {nullptr, nullptr};
    unsigned* hand_flag[2] = {nullptr, nullptr};
    unsigned* hand_ack = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    for (int sl = 0; sl < 2; ++sl) {
        CHECK_CUDA(cudaHostAlloc(&hand[sl], (size_t) max_T * row_bytes, cudaHostAllocMapped));
        CHECK_CUDA(cudaHostAlloc(&hand_flag[sl], 128 * sizeof(unsigned), cudaHostAllocMapped));
        std::memset(hand_flag[sl], 0, 128 * sizeof(unsigned));
    }
    CHECK_CUDA(cudaHostAlloc(&hand_ack, 2 * 8 * 32 * sizeof(unsigned), cudaHostAllocMapped));
    std::memset(hand_ack, 0, 2 * 8 * 32 * sizeof(unsigned));

    // Pre-build deterministic host payloads per chunk
    std::vector<std::vector<uint8_t>> expected(sizes.size());
    for (size_t k = 0; k < sizes.size(); ++k) {
        const size_t nb = (size_t) sizes[k] * row_bytes;
        expected[k].resize(nb);
        for (size_t i = 0; i < nb; ++i) expected[k][i] = (uint8_t) ((k * 37 + i * 13 + 7) & 0xff);
    }

    std::atomic<bool> fail{false};
    std::string e0, e1;
    bool ok0 = false, ok1 = false;

    std::thread t0([&] {
        CHECK_CUDA(cudaSetDevice(0));
        for (size_t k = 0; k < sizes.size(); ++k) {
            const int T = sizes[k];
            const int slot = (int) (k % 2);
            const unsigned win = (unsigned) (k + 1);
            if (k >= 2) {
                if (!ds4_host_wait_at_least(hand_ack + (size_t) slot * 8 * 32, win - 2, &fail)) {
                    e0 = kPeerFailed;
                    return;
                }
                wait_flags(hand_ack + (size_t) slot * 8 * 32, 1, 32, win - 2, s0);
            }
            const uint8_t* p = expected[k].data();
            const size_t nh = (size_t) T * spec.hr, np = (size_t) T * spec.pr, nk = (size_t) T * spec.kr,
                         nc = (size_t) T * spec.cr;
            CHECK_CUDA(cudaMemcpyAsync(d0.h, p, nh, cudaMemcpyHostToDevice, s0));
            CHECK_CUDA(cudaMemcpyAsync(d0.pre, p + nh, np, cudaMemcpyHostToDevice, s0));
            CHECK_CUDA(cudaMemcpyAsync(d0.topk, p + nh + np, nk, cudaMemcpyHostToDevice, s0));
            CHECK_CUDA(cudaMemcpyAsync(d0.cand, p + nh + np + nk, nc, cudaMemcpyHostToDevice, s0));
            HandPipeBufs b{d0.h, d0.pre, d0.topk, d0.cand, spec.hr, spec.pr, spec.kr, spec.cr};
            if (!ds4_hand_pipe_tx(hand[slot], hand_flag[slot], win, b, T, s0, e0)) {
                fail.store(true, std::memory_order_release);
                return;
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(s0));
        ok0 = true;
    });

    std::thread t1([&] {
        CHECK_CUDA(cudaSetDevice(1));
        std::vector<uint8_t> got;
        for (size_t k = 0; k < sizes.size(); ++k) {
            const int T = sizes[k];
            const int slot = (int) (k % 2);
            const unsigned win = (unsigned) (k + 1);
            HandPipeBufs b{d1.h, d1.pre, d1.topk, d1.cand, spec.hr, spec.pr, spec.kr, spec.cr};
            if (!ds4_hand_pipe_rx(hand[slot], hand_flag[slot], win, b, T, s1, &fail, e1)) {
                fail.store(true, std::memory_order_release);
                return;
            }
            set_flag(hand_ack + (size_t) slot * 8 * 32, win, s1);
            CHECK_CUDA(cudaStreamSynchronize(s1));

            const size_t nh = (size_t) T * spec.hr, np = (size_t) T * spec.pr, nk = (size_t) T * spec.kr,
                         nc = (size_t) T * spec.cr;
            got.assign(nh + np + nk + nc, 0);
            CHECK_CUDA(cudaMemcpy(got.data(), d1.h, nh, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + nh, d1.pre, np, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + nh + np, d1.topk, nk, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + nh + np + nk, d1.cand, nc, cudaMemcpyDeviceToHost));
            if (got != expected[k]) {
                e1 = "payload mismatch at chunk " + std::to_string(k);
                fail.store(true, std::memory_order_release);
                return;
            }
        }
        ok1 = true;
    });

    t0.join();
    t1.join();
    CHECK(ok0 && ok1, ("happy path failed: e0=" + e0 + " e1=" + e1).c_str());

    CHECK_CUDA(cudaSetDevice(0));
    cudaStreamDestroy(s0);
    for (int sl = 0; sl < 2; ++sl) { cudaFreeHost(hand[sl]); cudaFreeHost(hand_flag[sl]); }
    cudaFreeHost(hand_ack);
    CHECK_CUDA(cudaSetDevice(1));
    cudaStreamDestroy(s1);
    free_dev(0, d0);
    free_dev(1, d1);
    std::printf("PASS: test_2gpu_happy_path (5 chunks: 256/257/343/341/254, byte-exact)\n");
}

// Inject a mid-segment D2H failure on GPU 0 (segment 2 of 4) and verify GPU 1 exits without hanging.
void test_2gpu_mid_segment_d2h_failure(const HandPipeBufs& spec) {
    const int T = 256;
    const size_t row_bytes = spec.hr + spec.pr + spec.kr + spec.cr;
    DevBufs d0{}, d1{};
    alloc_dev(0, T, spec, d0);
    alloc_dev(1, T, spec, d1);

    cudaStream_t s0{}, s1{};
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamCreate(&s0));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamCreate(&s1));

    uint8_t* hand = nullptr;
    unsigned* hand_flag = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaHostAlloc(&hand, (size_t) T * row_bytes, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&hand_flag, 128 * sizeof(unsigned), cudaHostAllocMapped));
    std::memset(hand_flag, 0, 128 * sizeof(unsigned));

    std::atomic<bool> fail{false};
    std::string e0, e1;
    bool ok0 = true, ok1 = true;

    const auto t_start = std::chrono::steady_clock::now();
    std::thread t0([&] {
        CHECK_CUDA(cudaSetDevice(0));
        HandPipeBufs b{d0.h, d0.pre, d0.topk, d0.cand, spec.hr, spec.pr, spec.kr, spec.cr};
        // Fail at segment 2 of 4 (segments 0 and 1 already signaled, segment 2 never sets flag)
        ok0 = ds4_hand_pipe_tx(hand, hand_flag, 1, b, T, s0, e0, /*fail_seg=*/2);
        if (!ok0) fail.store(true, std::memory_order_release);
        cudaStreamSynchronize(s0);
    });
    std::thread t1([&] {
        CHECK_CUDA(cudaSetDevice(1));
        HandPipeBufs b{d1.h, d1.pre, d1.topk, d1.cand, spec.hr, spec.pr, spec.kr, spec.cr};
        ok1 = ds4_hand_pipe_rx(hand, hand_flag, 1, b, T, s1, &fail, e1);
        if (!ok1) fail.store(true, std::memory_order_release);
        cudaStreamSynchronize(s1);
    });
    t0.join();
    t1.join();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t_start)
                        .count();

    CHECK(!ok0, "sender must fail on injected segment 2 D2H error");
    CHECK(!ok1, "receiver must abort instead of hanging when sender fails mid-segment");
    CHECK(e1 == kPeerFailed, "receiver must report peer failure");
    CHECK(ms < 2000, "mid-segment D2H failure abort took too long");

    CHECK_CUDA(cudaSetDevice(0));
    cudaStreamDestroy(s0);
    cudaFreeHost(hand);
    cudaFreeHost(hand_flag);
    CHECK_CUDA(cudaSetDevice(1));
    cudaStreamDestroy(s1);
    free_dev(0, d0);
    free_dev(1, d1);
    std::printf("PASS: test_2gpu_mid_segment_d2h_failure (aborted in %lld ms, e0='%s', e1='%s')\n",
                (long long) ms, e0.c_str(), e1.c_str());
}

// Inject a mid-segment H2D failure on GPU 1 (chunk 0, segment 2 -> no ACK sent) and verify GPU 0
// waiting on hand_ack for slot reuse at chunk 2 exits cleanly without hanging.
void test_2gpu_lost_ack_failure(const HandPipeBufs& spec) {
    const int T = 256;
    const size_t row_bytes = spec.hr + spec.pr + spec.kr + spec.cr;
    DevBufs d0{}, d1{};
    alloc_dev(0, T, spec, d0);
    alloc_dev(1, T, spec, d1);

    cudaStream_t s0{}, s1{};
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamCreate(&s0));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamCreate(&s1));

    uint8_t* hand[2] = {nullptr, nullptr};
    unsigned* hand_flag[2] = {nullptr, nullptr};
    unsigned* hand_ack = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    for (int sl = 0; sl < 2; ++sl) {
        CHECK_CUDA(cudaHostAlloc(&hand[sl], (size_t) T * row_bytes, cudaHostAllocMapped));
        CHECK_CUDA(cudaHostAlloc(&hand_flag[sl], 128 * sizeof(unsigned), cudaHostAllocMapped));
        std::memset(hand_flag[sl], 0, 128 * sizeof(unsigned));
    }
    CHECK_CUDA(cudaHostAlloc(&hand_ack, 2 * 8 * 32 * sizeof(unsigned), cudaHostAllocMapped));
    std::memset(hand_ack, 0, 2 * 8 * 32 * sizeof(unsigned));

    std::atomic<bool> fail{false};
    std::string e0, e1;
    bool ok0 = true, ok1 = true;

    const auto t_start = std::chrono::steady_clock::now();
    std::thread t0([&] {
        CHECK_CUDA(cudaSetDevice(0));
        HandPipeBufs b{d0.h, d0.pre, d0.topk, d0.cand, spec.hr, spec.pr, spec.kr, spec.cr};
        for (int k = 0; k < 3; ++k) {
            const int slot = k % 2;
            const unsigned win = (unsigned) (k + 1);
            if (k >= 2) {
                if (!ds4_host_wait_at_least(hand_ack + (size_t) slot * 8 * 32, win - 2, &fail)) {
                    ok0 = false;
                    e0 = kPeerFailed;
                    break;
                }
            }
            if (!ds4_hand_pipe_tx(hand[slot], hand_flag[slot], win, b, T, s0, e0)) {
                ok0 = false;
                fail.store(true, std::memory_order_release);
                break;
            }
        }
        cudaStreamSynchronize(s0);
    });
    std::thread t1([&] {
        CHECK_CUDA(cudaSetDevice(1));
        HandPipeBufs b{d1.h, d1.pre, d1.topk, d1.cand, spec.hr, spec.pr, spec.kr, spec.cr};
        // Fail mid-segment on chunk 0 so hand_ack for slot 0 is never signaled
        ok1 = ds4_hand_pipe_rx(hand[0], hand_flag[0], 1, b, T, s1, &fail, e1, /*fail_seg=*/2);
        if (!ok1) fail.store(true, std::memory_order_release);
        cudaStreamSynchronize(s1);
    });
    t0.join();
    t1.join();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t_start)
                        .count();

    CHECK(!ok1, "receiver must fail on injected segment 2 H2D error");
    CHECK(!ok0, "sender waiting on lost ACK must abort instead of hanging");
    CHECK(e0 == kPeerFailed, "sender must report peer failure");
    CHECK(ms < 2000, "lost-ACK abort took too long");

    CHECK_CUDA(cudaSetDevice(0));
    cudaStreamDestroy(s0);
    for (int sl = 0; sl < 2; ++sl) { cudaFreeHost(hand[sl]); cudaFreeHost(hand_flag[sl]); }
    cudaFreeHost(hand_ack);
    CHECK_CUDA(cudaSetDevice(1));
    cudaStreamDestroy(s1);
    free_dev(0, d0);
    free_dev(1, d1);
    std::printf("PASS: test_2gpu_lost_ack_failure (aborted in %lld ms, e0='%s', e1='%s')\n",
                (long long) ms, e0.c_str(), e1.c_str());
}

}  // namespace

int main() {
    test_chunk_planner();

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP: need >= 2 CUDA GPUs for 2-GPU hand-off tests (found %d)\n", ndev);
        return 77;
    }

    HandPipeBufs spec{};
    spec.hr = 4096;  // compact row strides for fast 2-GPU test
    spec.pr = 32;
    spec.kr = 128;
    spec.cr = 128;

    test_2gpu_happy_path(spec);
    test_2gpu_mid_segment_d2h_failure(spec);
    test_2gpu_lost_ack_failure(spec);
    std::printf("ALL ds4_hand_pipe_test CHECKS PASSED\n");
    return 0;
}
