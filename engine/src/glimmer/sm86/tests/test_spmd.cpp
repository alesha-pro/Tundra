// SPDX-License-Identifier: MIT
#include "glimmer/tp/spmd.hpp"
#include "glimmer/runtime/graph.cuh"
#include "strata/tp/comm.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using glimmer::spmd::Group;
using glimmer::spmd::Partition;
using strata::tp::check;
using tundra::mgpu::Algorithm;

namespace {
constexpr int H = Group::hidden, Max = 64;
static_assert(Partition::for_rank(2, 1).end == 52);
static_assert(Partition::for_rank(4, 0).end == 26);
static_assert(Partition::for_rank(4, 2).begin == 26);
static_assert(Partition::for_rank(4, 3).lane == 1);
static_assert(Partition::for_rank(4, 0, 24).end == 24);
static_assert(Partition::for_rank(4, 2, 24).begin == 24);
static_assert(Partition::for_rank(4, 0, 28).end == 28);
static_assert(Partition::for_rank(4, 2, 28).begin == 28);
static_assert(Partition::forward_taps(24) == 2);
static_assert(Partition::forward_taps(26) == 3);
static_assert(Partition::forward_taps(28) == 3);

const char* algo_name(Algorithm a) noexcept {
    switch (a) {
        case Algorithm::Posted:    return "Posted";
        case Algorithm::Mapped:    return "Mapped";
        case Algorithm::UvaD2D:    return "UvaD2D";
        case Algorithm::Xor4:      return "Xor4";
        case Algorithm::PinnedDma: return "PinnedDma";
    }
    return "Unknown";
}

struct Rank {
    cudaStream_t stream{};
    int dev{};
    float* seed_partial{};
    float* partial{};
    unsigned short* seed_taps{};
    unsigned short* taps{};
    unsigned short* seed_x{};
    unsigned short* x{};
    unsigned short* seed_res{};
    unsigned short* res{};
    float* remote{};
    void init(int id) {
        check(cudaSetDevice(dev = id), "device");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        check(cudaMalloc(&seed_partial, H * Max * 4), "seed_partial");
        check(cudaMalloc(&partial, H * Max * 4), "partial");
        check(cudaMalloc(&seed_taps, H * Max * 5 * 2), "seed_taps");
        check(cudaMalloc(&taps, H * Max * 5 * 2), "taps");
        check(cudaMalloc(&seed_x, H * Max * 2), "seed_norm");
        check(cudaMalloc(&x, H * Max * 2), "norm");
        check(cudaMalloc(&seed_res, H * Max * 2), "seed_residual");
        check(cudaMalloc(&res, H * Max * 2), "residual");
        check(cudaMalloc(&remote, 4), "remote");
    }
    ~Rank() {
        cudaSetDevice(dev);
        cudaStreamDestroy(stream);
        cudaFree(seed_partial);
        cudaFree(partial);
        cudaFree(seed_taps);
        cudaFree(taps);
        cudaFree(seed_x);
        cudaFree(x);
        cudaFree(seed_res);
        cudaFree(res);
        cudaFree(remote);
    }
};

// Write iteration-dependent distinct float inputs into seed_partial and distinct byte markers
// into seed_taps/seed_res/seed_x BEFORE each replay so stale-data masking is impossible!
void stage_iteration_inputs(Rank* ranks, int nr, int m, int iter) {
    const int stride = std::max(16, m);
    for (int i = 0; i < nr; ++i) {
        auto& r = ranks[i];
        check(cudaSetDevice(r.dev), "stage dev");
        const float val = float((iter + 1) * 10 + (i + 1)) * 0.25f;
        std::vector<float> fp(size_t(m) * size_t(H), val);
        check(cudaMemcpyAsync(r.seed_partial, fp.data(), fp.size() * sizeof(float),
                              cudaMemcpyHostToDevice, r.stream),
              "stage partial");
        const int mark = ((iter * 17) + (i + 1)) & 0xFF;
        check(cudaMemsetAsync(r.seed_taps, mark, size_t(5) * size_t(stride) * size_t(H) * 2u, r.stream),
              "stage taps");
        check(cudaMemsetAsync(r.seed_res, mark, size_t(m) * size_t(H) * 2u, r.stream), "stage res");
        check(cudaMemsetAsync(r.seed_x, mark, size_t(m) * size_t(H) * 2u, r.stream), "stage x");
        check(cudaStreamSynchronize(r.stream), "stage sync");
    }
}

void verify_full_outputs(Rank* ranks, int nr, int m, int iter, int cut,
                         bool check_sum, bool check_boundary, bool check_exchange) {
    const int fwd_taps = Partition::forward_taps(cut);
    const int stride = std::max(16, m);
    for (int i = 0; i < nr; ++i) {
        auto& r = ranks[i];
        check(cudaSetDevice(r.dev), "read device");
        const int base = i & ~1;
        const float v0 = float((iter + 1) * 10 + (base + 1)) * 0.25f;
        const float v1 = float((iter + 1) * 10 + (base + 2)) * 0.25f;
        const float expected_sum = v0 + v1;
        if (check_sum) {
            std::vector<float> got(size_t(m) * size_t(H));
            check(cudaMemcpy(got.data(), r.partial, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  "read sum");
            for (size_t idx = 0; idx < got.size(); ++idx) {
                if (got[idx] != expected_sum) {
                    throw std::runtime_error(
                        "bad sum at rank=" + std::to_string(i) + " iter=" + std::to_string(iter) +
                        " m=" + std::to_string(m) + " got=" + std::to_string(got[idx]) +
                        " exp=" + std::to_string(expected_sum));
                }
            }
        }
        if (check_exchange) {
            float got_ex = 0.0f;
            check(cudaMemcpy(&got_ex, r.remote, sizeof(float), cudaMemcpyDeviceToHost), "read exchange");
            const float expected_ex = check_sum ? expected_sum : float((iter + 1) * 10 + ((i ^ 1) + 1)) * 0.25f;
            if (got_ex != expected_ex) {
                throw std::runtime_error(
                    "bad exchange at rank=" + std::to_string(i) + " iter=" + std::to_string(iter) +
                    " got=" + std::to_string(got_ex) + " exp=" + std::to_string(expected_ex));
            }
        }
        if (check_boundary) {
            auto check_bytes = [&](void* ptr, int expected_byte, const char* what) {
                std::vector<unsigned char> bytes(size_t(m) * size_t(H) * 2u);
                check(cudaMemcpy(bytes.data(), ptr, bytes.size(), cudaMemcpyDeviceToHost), "read boundary");
                for (unsigned char b : bytes) {
                    if (int(b) != expected_byte) {
                        throw std::runtime_error(
                            std::string("bad boundary ") + what + " at rank=" + std::to_string(i) +
                            " iter=" + std::to_string(iter) + " got=" + std::to_string(int(b)) +
                            " exp=" + std::to_string(expected_byte));
                    }
                }
            };
            const int s0_mark = ((iter * 17) + (1 + (i % 2))) & 0xFF;
            const int s1_mark = ((iter * 17) + (3 + (i % 2))) & 0xFF;
            check_bytes(r.res, s0_mark, "res");
            check_bytes(r.x, s1_mark, "x");
            for (int j = 0; j < 5; ++j) {
                check_bytes(r.taps + size_t(j) * size_t(stride) * size_t(H),
                            (j < fwd_taps) ? s0_mark : s1_mark, "taps");
            }
        }
    }
}

void run_width_with_changing_replays(Group& group, Rank* ranks, int nr, int m, int cut,
                                     bool eager, int replays,
                                     bool do_sum, bool do_boundary, bool do_exchange) {
    const int stride = std::max(16, m);
    glimmer::Graph graph;
    auto capture_or_run_once = [&](bool do_capture) {
        std::thread workers[4];
        std::exception_ptr errors[4]{};
        for (int i = 0; i < nr; ++i) {
            workers[i] = std::thread([&, i] {
                try {
                    auto& r = ranks[i];
                    auto p = Partition::for_rank(nr, i, cut);
                    check(cudaSetDevice(r.dev), "device");
                    auto enqueue = [&] {
                        check(cudaMemcpyAsync(r.partial, r.seed_partial, size_t(m) * size_t(H) * 4u,
                                              cudaMemcpyDeviceToDevice, r.stream), "copy partial");
                        if (do_boundary) {
                            check(cudaMemcpyAsync(r.taps, r.seed_taps,
                                                  size_t(5) * size_t(stride) * size_t(H) * 2u,
                                                  cudaMemcpyDeviceToDevice, r.stream), "copy taps");
                            check(cudaMemcpyAsync(r.res, r.seed_res, size_t(m) * size_t(H) * 2u,
                                                  cudaMemcpyDeviceToDevice, r.stream), "copy res");
                            check(cudaMemcpyAsync(r.x, r.seed_x, size_t(m) * size_t(H) * 2u,
                                                  cudaMemcpyDeviceToDevice, r.stream), "copy x");
                        }
                        if (do_sum && do_boundary) {
                            if (!p.stage) group.reduce(i, m, m > 16);
                            group.boundary(i, m, r.res, r.x, r.taps, true, false);
                            if (p.stage) group.reduce(i, m, m > 16);
                            group.boundary(i, m, r.res, r.x, r.taps, true, true);
                        } else if (do_sum) {
                            group.reduce(i, m, m > 16);
                        } else if (do_boundary) {
                            group.boundary(i, m, r.res, r.x, r.taps, true, false);
                            group.boundary(i, m, r.res, r.x, r.taps, true, true);
                        }
                        if (do_exchange) {
                            group.exchange(i, r.partial, r.remote, 4);
                        }
                    };
                    if (do_capture) check(group.capture(i, graph, enqueue), "capture");
                    else enqueue();
                } catch (...) {
                    errors[i] = std::current_exception();
                    group.cancel(errors[i]);
                }
            });
        }
        for (int i = 0; i < nr; ++i) workers[i].join();
        for (int i = 0; i < nr; ++i) if (errors[i]) std::rethrow_exception(errors[i]);
    };

    if (eager) {
        for (int iter = 0; iter < replays; ++iter) {
            stage_iteration_inputs(ranks, nr, m, iter);
            capture_or_run_once(false);
            for (int i = 0; i < nr; ++i) {
                check(cudaSetDevice(ranks[i].dev), "sync dev");
                check(cudaStreamSynchronize(ranks[i].stream), "sync");
            }
            group.verify();
            verify_full_outputs(ranks, nr, m, iter, cut, do_sum, do_boundary, do_exchange);
        }
        return;
    }

    // Capture once, then replay `replays` times with DIFFERENT staged inputs checked on EVERY replay!
    stage_iteration_inputs(ranks, nr, m, 0);
    capture_or_run_once(true);
    for (int iter = 0; iter < replays; ++iter) {
        stage_iteration_inputs(ranks, nr, m, iter);
        check(cudaSetDevice(ranks[0].dev), "launch dev");
        check(graph.replay(ranks[0].stream), "replay");
        for (int i = 0; i < nr; ++i) {
            check(cudaSetDevice(ranks[i].dev), "sync dev");
            check(cudaStreamSynchronize(ranks[i].stream), "sync");
        }
        group.verify();
        verify_full_outputs(ranks, nr, m, iter, cut, do_sum, do_boundary, do_exchange);
    }
}

void test(bool host, bool eager, int cut = glimmer::spmd::kDefaultStageCut) {
    // Two logical pipeline stages on the same two GPUs, with reversed
    // ordinals for the second pair. Every pair and vertical link is real.
    const std::vector<int> ids{0, 1, 1, 0};
    Rank ranks[4];
    tundra::mgpu::TransportConfig cfg;
    cfg.force_p2p_off = host;
    cfg.wire = tundra::mgpu::WireFormat::FP32_Strict;
    Group group(ids, Max, cfg, cut);
    for (int i = 0; i < 4; ++i) {
        ranks[i].init(ids[i]);
        group.bind(i, ranks[i].stream, ranks[i].partial);
    }
    const std::vector<int> widths = (cut == glimmer::spmd::kDefaultStageCut)
        ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 16, 64}
        : std::vector<int>{1, 16};
    for (int m : widths) {
        run_width_with_changing_replays(group, ranks, 4, m, cut, eager, /*replays=*/3,
                                        /*do_sum=*/true, /*do_boundary=*/true, /*do_exchange=*/true);
    }
    const auto links = group.links_for(0);
    std::printf("PASS mapped_requested=%d peer=%d spin=%d eager=%d cut=%d widths=%zu algo_m1=%s algo_m2=%s algo_m16=%s\n",
                int(host), int(links.peer), int(links.spin), int(eager), cut, widths.size(),
                algo_name(group.algorithm_for(0, 1, false)),
                algo_name(group.algorithm_for(0, 2, false)),
                algo_name(group.algorithm_for(0, 16, false)));
}

// P1-7 Parameterized CUDA Graph racecheck localization ladder:
//   --localize <step> [host:0|1] [M:1|2|16|64]
// Steps:
//   1gpu       -> single-device CUDA Graph (changing-input copy + verify on every replay)
//   fork_join  -> 2-device CUDA Graph fork/join with zero peer exchange
//   transfer   -> 2-device CUDA Graph fork/join + transfer only (verified per replay)
//   sum        -> 2-device CUDA Graph fork/join + SUM (all_reduce) only (verified per replay)
//   boundary   -> 4-rank (2-GPU) CUDA Graph fork/join + boundary only (verified per replay)
//   full       -> 4-rank (2-GPU) CUDA Graph full (reduce + boundary + exchange, verified per replay)
//   per_device -> 2 independent per-device CUDA Graphs (no cross-device edges) + SUM (verified per replay)
//   repeat     -> 2-device CUDA Graph SUM replayed 4x at M with changing inputs verified on every replay
//   seq_1_2    -> 2-device CUDA Graph M=1 then M=2 on same Group (transition Posted/Mapped -> UvaD2D/PinnedDma)
//   seq_2_1    -> 2-device CUDA Graph M=2 then M=1 on same Group (transition UvaD2D/PinnedDma -> Posted/Mapped)
void localize(const std::string& step, bool host, int m) {
    if (m <= 0 || m > Max) throw std::invalid_argument("invalid localize M=" + std::to_string(m));
    if (step == "1gpu") {
        Rank r;
        r.init(0);
        glimmer::Graph g;
        stage_iteration_inputs(&r, 1, m, 0);
        check(g.capture(r.stream, [&](cudaStream_t st) {
            return cudaMemcpyAsync(r.partial, r.seed_partial, size_t(m) * size_t(H) * 4u,
                                   cudaMemcpyDeviceToDevice, st);
        }), "1gpu capture");
        for (int iter = 0; iter < 3; ++iter) {
            stage_iteration_inputs(&r, 1, m, iter);
            check(g.replay(r.stream), "1gpu replay");
            check(cudaStreamSynchronize(r.stream), "1gpu sync");
            std::vector<float> got(size_t(m) * size_t(H));
            check(cudaMemcpy(got.data(), r.partial, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "1gpu D2H");
            const float exp_v = float((iter + 1) * 10 + 1) * 0.25f;
            for (float v : got) {
                if (v != exp_v) throw std::runtime_error("1gpu replay mismatch");
            }
        }
        std::printf("LOCALIZE PASS step=%s host=%d m=%d\n", step.c_str(), int(host), m);
        return;
    }

    const bool four = (step == "boundary" || step == "full");
    const std::vector<int> ids = four ? std::vector<int>{0, 1, 1, 0} : std::vector<int>{0, 1};
    const int nr = int(ids.size());
    Rank ranks[4];
    tundra::mgpu::TransportConfig cfg;
    cfg.force_p2p_off = host;
    cfg.wire = tundra::mgpu::WireFormat::FP32_Strict;
    Group group(ids, Max, cfg);
    for (int i = 0; i < nr; ++i) {
        ranks[i].init(ids[i]);
        group.bind(i, ranks[i].stream, ranks[i].partial);
    }
    const auto links = group.links_for(0);
    const auto actual_algo = group.algorithm_for(0, m, m > 16);
    if (host && links.peer) {
        throw std::runtime_error("P1-7: host=1 requested but Transport selected peer=1");
    }
    if (m == 1 && links.spin) {
        const Algorithm exp_m1 = links.peer ? Algorithm::Posted : Algorithm::Mapped;
        if (actual_algo != exp_m1) {
            throw std::runtime_error(std::string("P1-7: M=1 spin=1 expected ") + algo_name(exp_m1) +
                                     " got " + algo_name(actual_algo));
        }
    }
    if (m >= 2) {
        const Algorithm exp_big = links.peer ? Algorithm::UvaD2D : Algorithm::PinnedDma;
        if (actual_algo != exp_big) {
            throw std::runtime_error(std::string("P1-7: M=") + std::to_string(m) + " expected " +
                                     algo_name(exp_big) + " got " + algo_name(actual_algo));
        }
    }
    std::fprintf(stderr, "LOCALIZE START step=%s host=%d m=%d bytes=%zu peer=%d spin=%d algo=%s\n",
                 step.c_str(), int(host), m, size_t(m) * size_t(H) * 4u,
                 int(links.peer), int(links.spin), algo_name(actual_algo));

    if (step == "per_device") {
        glimmer::Graph graphs[2];
        std::thread cap[2];
        std::exception_ptr errs[2]{};
        stage_iteration_inputs(ranks, 2, m, 0);
        for (int i = 0; i < 2; ++i) {
            cap[i] = std::thread([&, i] {
                try {
                    check(cudaSetDevice(ranks[i].dev), "dev");
                    check(graphs[i].capture(ranks[i].stream, [&](cudaStream_t st) {
                        check(cudaMemcpyAsync(ranks[i].partial, ranks[i].seed_partial,
                                              size_t(m) * size_t(H) * 4u, cudaMemcpyDeviceToDevice, st), "copy");
                        group.reduce(i, m, m > 16);
                        return cudaGetLastError();
                    }), "per_device capture");
                } catch (...) {
                    errs[i] = std::current_exception();
                    group.cancel(errs[i]);
                }
            });
        }
        for (auto& t : cap) t.join();
        for (auto& e : errs) if (e) std::rethrow_exception(e);
        for (int iter = 0; iter < 3; ++iter) {
            stage_iteration_inputs(ranks, 2, m, iter);
            std::thread run[2];
            for (int i = 0; i < 2; ++i) {
                run[i] = std::thread([&, i] {
                    try {
                        check(cudaSetDevice(ranks[i].dev), "dev");
                        check(graphs[i].replay(ranks[i].stream), "per_device replay");
                        check(cudaStreamSynchronize(ranks[i].stream), "per_device sync");
                    } catch (...) {
                        errs[i] = std::current_exception();
                    }
                });
            }
            for (auto& t : run) t.join();
            for (auto& e : errs) if (e) std::rethrow_exception(e);
            group.verify();
            verify_full_outputs(ranks, 2, m, iter, glimmer::spmd::kDefaultStageCut, true, false, false);
        }
        std::printf("LOCALIZE PASS step=%s host=%d m=%d peer=%d spin=%d algo=%s\n",
                    step.c_str(), int(host), m, int(links.peer), int(links.spin), algo_name(actual_algo));
        return;
    }

    if (step == "seq_1_2" || step == "seq_2_1") {
        const int first_m = (step == "seq_1_2") ? 1 : 2;
        const int second_m = (step == "seq_1_2") ? 2 : 1;
        run_width_with_changing_replays(group, ranks, 2, first_m, glimmer::spmd::kDefaultStageCut,
                                        false, 3, true, false, false);
        run_width_with_changing_replays(group, ranks, 2, second_m, glimmer::spmd::kDefaultStageCut,
                                        false, 3, true, false, false);
        std::printf("LOCALIZE PASS step=%s host=%d peer=%d spin=%d algo_first=%s algo_second=%s\n",
                    step.c_str(), int(host), int(links.peer), int(links.spin),
                    algo_name(group.algorithm_for(0, first_m, false)),
                    algo_name(group.algorithm_for(0, second_m, false)));
        return;
    }

    const bool do_sum = (step == "sum" || step == "full" || step == "repeat");
    const bool do_boundary = (step == "boundary" || step == "full");
    const bool do_exchange = (step == "transfer" || step == "full");
    if (!do_sum && !do_boundary && !do_exchange && step != "fork_join") {
        throw std::invalid_argument("unknown localize step: " + step);
    }
    const int reps = (step == "repeat") ? 4 : 3;
    run_width_with_changing_replays(group, ranks, nr, m, glimmer::spmd::kDefaultStageCut,
                                    false, reps, do_sum, do_boundary, do_exchange);
    std::printf("LOCALIZE PASS step=%s host=%d m=%d peer=%d spin=%d algo=%s replays=%d\n",
                step.c_str(), int(host), m, int(links.peer), int(links.spin), algo_name(actual_algo), reps);
}
} // namespace

int main(int argc, char** argv) {
    int n = 0;
    const bool is_1gpu = (argc >= 3 && std::string(argv[1]) == "--localize" && std::string(argv[2]) == "1gpu");
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < (is_1gpu ? 1 : 2)) return 77;
    try {
        const char* env_host = std::getenv("GLIMMER_TP_HOST");
        const bool default_host = (env_host && std::atoi(env_host) != 0);
        if (argc >= 3 && std::string(argv[1]) == "--localize") {
            const bool host = (argc >= 4) ? (std::atoi(argv[3]) != 0) : default_host;
            const int m = (argc >= 5) ? std::atoi(argv[4]) : 16;
            localize(argv[2], host, m);
            return 0;
        }
        const bool eager = std::getenv("TUNDRA_TEST_EAGER") != nullptr;
        for (bool host : {false, true}) {
            if ((argc == 1 && !env_host) || (argc >= 2 && std::atoi(argv[1]) == int(host)) ||
                (argc == 1 && env_host && default_host == host)) {
                test(host, eager, 26);
                test(host, eager, 24);
                test(host, eager, 28);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL test_spmd: %s\n", e.what());
        return 1;
    }
}
