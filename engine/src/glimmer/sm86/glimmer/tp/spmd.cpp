// SPDX-License-Identifier: MIT
#include "spmd.hpp"
#include "strata/tp/comm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace glimmer::spmd {
using strata::tp::check;
using strata::tp::Restore;
using namespace tundra::mgpu;

namespace {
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
} // namespace

Group::Group(const std::vector<int>& ids, int rows, TransportConfig config, int stage_cut)
    : devices(ids), count(int(ids.size())), cut_(stage_cut) {
    Partition::for_rank(count, 0, cut_);
    if (rows < 16 || rows > 512) throw std::invalid_argument("invalid Glimmer transport capacity");
    if (const char* v = std::getenv("TUNDRA_MGPU_FP32"); v && std::atoi(v)) {
        config.wire = WireFormat::FP32_Strict;
    }
    const char* wire_name = (config.wire == WireFormat::FP32_Strict) ? "fp32" : "bf16";
    for (int i = 0; i < count / 2; ++i) {
        pair[i] = std::make_unique<Transport>(2, ids.data()+2*i, rows*hidden, config);
        const auto p = pair[i]->links();
        const auto a1 = pair[i]->select(1 * hidden, SizeClass::SmallDecode);
        const auto a16 = pair[i]->select(std::min(rows, 16) * hidden, SizeClass::SmallDecode);
        const auto apf = pair[i]->select(rows * hidden, SizeClass::LargePrefill);
        std::fprintf(stderr,
            "Glimmer TP2 stage=%d devices=%d,%d peer=%d verified=%d spin=%d wire=%s cut=%d "
            "algo_m1=%s algo_m16=%s algo_prefill=%s\n",
            i, ids[2*i], ids[2*i+1], int(p.peer), p.verified, int(p.spin), wire_name, cut_,
            algo_name(a1), algo_name(a16), algo_name(apf));
        if (count == 4) {
            const int column_ids[]{ids[i], ids[i+2]};
            link[i] = std::make_unique<Transport>(2, column_ids, rows*hidden, config);
        }
    }
}
Algorithm Group::algorithm_for(int stage_idx, int rows, bool prefill) const {
    if (stage_idx < 0 || stage_idx >= count / 2 || !pair[stage_idx]) {
        throw std::out_of_range("invalid Glimmer stage index");
    }
    return pair[stage_idx]->select(rows * hidden, prefill ? SizeClass::LargePrefill : SizeClass::SmallDecode);
}
Probe Group::links_for(int stage_idx) const {
    if (stage_idx < 0 || stage_idx >= count / 2 || !pair[stage_idx]) {
        throw std::out_of_range("invalid Glimmer stage index");
    }
    return pair[stage_idx]->links();
}
Probe Group::column_links_for(int lane) const {
    if (count != 4 || lane < 0 || lane >= 2 || !link[lane]) {
        throw std::out_of_range("invalid Glimmer column lane index");
    }
    return link[lane]->links();
}
Group::~Group() {
    int original=-1;
    cudaGetDevice(&original);
    for (int i = 0; i < count; ++i) if (edge[i]) {
        cudaSetDevice(devices[i]);
        cudaEventDestroy(edge[i]);
    }
    if(original>=0)cudaSetDevice(original);
}
void Group::bind(int rank, cudaStream_t stream, float* partial) {
    streams[rank] = stream;
    data[rank].partial = partial;
    check(cudaEventCreateWithFlags(&edge[rank], cudaEventDisableTiming), "Glimmer graph edge");
}
void Group::connect(int from, int to) {
    Restore restore;
    check(cudaSetDevice(devices[from]), "capture producer");
    check(cudaEventRecord(edge[from], streams[from]), "capture fork");
    check(cudaSetDevice(devices[to]), "capture consumer");
    check(cudaStreamWaitEvent(streams[to], edge[from]), "capture join");
}
void Group::reduce(int rank, int rows, bool prefill) {
    const int i = rank / 2, base = i * 2;
    stage[i].meet(2, [&] {
        float* values[]{data[base].partial, data[base+1].partial};
        pair[i]->all_reduce(values, rows*hidden, streams+base,
                            prefill ? SizeClass::LargePrefill : SizeClass::SmallDecode);
    });
}
void Group::exchange(int rank, void* send, void* recv, size_t bytes) {
    const int i = rank / 2, base = i * 2;
    data[rank].send = send;
    data[rank].recv = recv;
    stage[i].meet(2, [&] {
        for (int r = 0; r < 2; ++r)
            pair[i]->transfer(r, data[base+r].send, 1-r, data[base+1-r].recv, bytes, streams+base);
    });
}
void Group::boundary(int rank, int rows, void* res, void* norm, void* taps, bool output, bool returning) {
    const int lane = rank % 2;
    auto& local = data[rank];
    local.residual = res;
    local.norm = norm;
    local.taps = taps;
    column[lane].meet(2, [&] {
        auto& a = data[lane];
        auto& b = data[lane+2];
        cudaStream_t s[]{streams[lane], streams[lane+2]};
        const size_t bytes = size_t(rows)*hidden*2;
        const size_t stride = size_t(rows < 16 ? 16 : rows)*hidden*2;
        auto& bus = *link[lane];
        if (!returning) {
            bus.transfer(0,a.residual,1,b.residual,bytes,s);
        } else if (output) {
            bus.transfer(1,b.norm,0,a.norm,bytes,s);
        }
        // The drafter is replicated. Both copies append identical taps,
        // while each target stage keeps its own KV and rollback state.
        const int fwd_taps = Partition::forward_taps(cut_);
        for (int j = returning ? fwd_taps : 0; j < (returning ? 5 : fwd_taps); ++j) {
            auto x = static_cast<char*>(a.taps) + j*stride;
            auto y = static_cast<char*>(b.taps) + j*stride;
            if (returning) bus.transfer(1,y,0,x,bytes,s);
            else bus.transfer(0,x,1,y,bytes,s);
        }
    });
}
cudaError_t Group::capture(int rank, Graph& graph, const std::function<void()>& enqueue) {
    auto barrier = [&]{ world.meet(count, []{}); };
    if (rank) {
        barrier();
        enqueue();
        barrier();
        return cudaSuccess;
    }
    return graph.capture(streams[0], [&](cudaStream_t) {
        for (int i = 1; i < count; ++i) connect(0, i);
        barrier();
        enqueue();
        barrier();
        for (int i = 1; i < count; ++i) connect(i, 0);
        return cudaGetLastError();
    });
}
void Group::verify() const {
    for (auto& b : pair) if (b) b->check_faults();
    for (auto& b : link) if (b) b->check_faults();
}
void Group::cancel(std::exception_ptr error) {
    world.cancel(error);
    for (auto& gate : stage) gate.cancel(error);
    for (auto& gate : column) gate.cancel(error);
}
} // namespace glimmer::spmd
