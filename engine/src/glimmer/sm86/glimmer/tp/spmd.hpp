// SPDX-License-Identifier: MIT
#pragma once
#include "tundra/parallel/transport.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <functional>
#include "glimmer/runtime/graph.cuh"
#include <stdexcept>
#include <vector>

namespace glimmer::spmd {
inline constexpr int kTotalLayers = 52;
inline constexpr int kDefaultStageCut = 26;
inline constexpr int kTapLayers[5] = {1, 13, 25, 37, 49};

struct Partition {
    int stage, lane, begin, end;
    static constexpr Partition for_rank(int ranks, int rank, int cut = kDefaultStageCut) {
        if ((ranks != 2 && ranks != 4) || rank < 0 || rank >= ranks)
            throw std::invalid_argument("Glimmer requires a pair per stage");
        if (ranks == 4 && (cut <= 0 || cut >= kTotalLayers))
            throw std::invalid_argument("Glimmer stage cut must be in (0, 52)");
        const int st = rank / 2;
        return {st, rank % 2, st == 0 ? 0 : cut, ranks == 2 ? kTotalLayers : (st == 0 ? cut : kTotalLayers)};
    }
    static constexpr int forward_taps(int cut = kDefaultStageCut) noexcept {
        int n = 0;
        for (int layer : kTapLayers) if (layer < cut) ++n;
        return n;
    }
};

// Coordinate enqueue only. One rank submits the common transport operation
// after both producers have finished recording their local work. No host
// rendezvous is executed by a replayed graph.
class Rendezvous {
    std::mutex mutex;
    std::condition_variable ready;
    unsigned generation = 0;
    int arrived = 0;
    std::exception_ptr failure;
public:
    void cancel(std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failure) failure = error;
        ready.notify_all();
    }
    template<class F> void meet(int ranks, F submit) {
        std::unique_lock<std::mutex> lock(mutex);
        if (failure) std::rethrow_exception(failure);
        const unsigned before = generation;
        if (++arrived == ranks) {
            try { submit(); }
            catch (...) { failure = std::current_exception(); }
            arrived = 0;
            ++generation;
            ready.notify_all();
        } else {
            ready.wait(lock, [&]{ return failure || before != generation; });
        }
        if (failure) std::rethrow_exception(failure);
    }
};

class Group {
    using Transport = tundra::mgpu::Transport;
    struct Buffers {
        float* partial{};
        void* send{};
        void* recv{};
        void* residual{};
        void* taps{};
        void* norm{};
    } data[4];
    std::vector<int> devices;
    cudaStream_t streams[4]{};
    cudaEvent_t edge[4]{};
    std::unique_ptr<Transport> pair[2], link[2];
    Rendezvous world, stage[2], column[2];
    int count;
    int cut_;
    void connect(int from, int to);
public:
    static constexpr int hidden = 6656;
    Group(const std::vector<int>& ids, int rows, tundra::mgpu::TransportConfig config,
          int stage_cut = kDefaultStageCut);
    ~Group();
    int cut() const noexcept { return cut_; }
    int ranks() const noexcept { return count; }
    tundra::mgpu::Algorithm algorithm_for(int stage_idx, int rows, bool prefill) const;
    tundra::mgpu::Probe links_for(int stage_idx) const;
    tundra::mgpu::Probe column_links_for(int lane) const;
    void bind(int rank, cudaStream_t stream, float* partial);
    void reduce(int rank, int rows, bool prefill);
    void exchange(int rank, void* send, void* recv, size_t bytes);
    void boundary(int rank, int rows, void* residual, void* norm, void* taps, bool output, bool returning);
    void verify() const;
    void cancel(std::exception_ptr error);
    // Event-based DMA and stage transfers must belong to the same capture.
    // Rank zero owns the executable and its stream orders successive launches.
    cudaError_t capture(int rank, Graph& graph, const std::function<void()>& enqueue);
};
} // namespace glimmer::spmd
