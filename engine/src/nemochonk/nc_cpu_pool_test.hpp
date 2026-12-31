// engine/src/nemochonk/nc_cpu_pool_test.hpp - tests of the CPU expert pool for the unit tests of both Nano engines.
// Include it after the engine's own nc_cpu_mxfp4.hpp.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <set>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

#ifdef __linux__
inline std::atomic<int> pool_held{0};
inline std::atomic<bool> pool_hold{false};
inline void hold_pool_thread(int) {
    const timespec ms{0, 1000000};
    for (++pool_held; pool_hold;) nanosleep(&ms, nullptr);
    --pool_held;
}
#endif

// On a busy machine a pool thread can wait for a processor. A job must not wait for a thread that has not started it.
// Stops every thread of a pool, runs a job, lets the threads come back while jobs of two sizes run, and compares every result.
template <class... Mode>
bool test_cpu_pool_late_threads(Mode... mode) {
    bool ok = true;
    double held_ms = 0;
#ifdef __linux__
    constexpr int H = 768, I = 4096, T = 6, N = 32;
    const std::vector<uint8_t> w1(I * H / 2, 0x21), w1_scale(I * H / 32, 126), w2(H * I / 2, 0x31), w2_scale(H * I / 32, 118);
    std::vector<float> x(T * H);
    for (int i = 0; i < T * H; ++i) x[i] = std::sin(float(i));
    CpuExpertGroup job;
    job.w1_packed = w1.data(); job.w1_scale = w1_scale.data();
    job.w2_packed = w2.data(); job.w2_scale = w2_scale.data();
    for (job.count = 0; job.count < T; ++job.count) { job.token_idx[job.count] = job.count; job.weight[job.count] = 1; }
    CpuExpertGroup small = job;
    small.count = 1;

    auto threads = [] {
        std::set<int> ids;
        for (auto& t : std::filesystem::directory_iterator("/proc/self/task")) ids.insert(std::stoi(t.path().filename()));
        return ids;
    };
    const auto others = threads();
    CpuMxfp4Pool pool(N, mode...);
    auto run = [&](const CpuExpertGroup& group) {
        std::vector<float> y(group.count * H);
        pool.start_groups_async(&group, 1, x.data(), y.data(), group.count, H, I, 16.f);
        pool.wait_groups_async();
        return y;
    };
    const auto want = run(job), want_small = run(small);
    const auto old = std::signal(SIGUSR1, hold_pool_thread);
    pool_hold = true;
    int n = 0;
    for (int id : threads()) if (!others.count(id)) n += !syscall(SYS_tgkill, getpid(), id, SIGUSR1);
    while (pool_held < n) std::this_thread::yield();
    std::thread release([] {
        for (int i = 0; i < 300 && pool_hold; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        pool_hold = false;
    });
    const auto start = std::chrono::steady_clock::now();
    ok = run(job) == want;
    held_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    pool_hold = false;
    release.join();
    for (int i = 0; ok && i < 1000; ++i) ok = run(job) == want && run(small) == want_small;
    while (pool_held) std::this_thread::yield();
    std::signal(SIGUSR1, old);
    ok &= n == N && held_ms < 150 && *std::max_element(want.begin(), want.end()) > 0;
#endif
    std::printf("[%s] CPU pool with every thread held: the job took %.1f ms\n", ok ? "PASS/CHECK" : "FAIL", held_ms);
    return ok;
}

// Idle threads must leave the processor to others, and the job that wakes them must come out the same.
template <class... Mode>
bool test_cpu_pool_idle(Mode... mode) {
    constexpr int H = 768, I = 4096;
    const std::vector<uint8_t> w1(I * H / 2, 0x21), w1_scale(I * H / 32, 126), w2(H * I / 2, 0x31), w2_scale(H * I / 32, 118);
    std::vector<float> x(H);
    for (int i = 0; i < H; ++i) x[i] = std::sin(float(i));
    CpuExpertGroup job;
    job.w1_packed = w1.data(); job.w1_scale = w1_scale.data();
    job.w2_packed = w2.data(); job.w2_scale = w2_scale.data();
    job.count = 1; job.weight[0] = 1;
    CpuMxfp4Pool pool(4, mode...);
    auto run = [&] {
        std::vector<float> y(H);
        pool.start_groups_async(&job, 1, x.data(), y.data(), 1, H, I, 16.f);
        pool.wait_groups_async();
        return y;
    };
    const auto want = run();
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    const auto start = std::clock();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const double idle = 1000. * (std::clock() - start) / CLOCKS_PER_SEC;
    bool ok = *std::max_element(want.begin(), want.end()) > 0;
#ifndef _WIN32  // clock() is wall time there
    ok &= idle < 100;
#endif
    // They fall asleep after about a second. A job that arrives just then must not be missed.
    for (int i = 0; ok && i < 4; ++i) {
        std::this_thread::sleep_for(std::chrono::microseconds(999500 + 300 * i));
        ok = run() == want;
    }
    std::printf("[%s] Idle CPU pool: %.0f ms of processor time in 200 ms\n", ok ? "PASS/CHECK" : "FAIL", idle);
    return ok;
}

}  // namespace strata::nemochonk
