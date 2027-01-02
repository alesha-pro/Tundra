// STRATA_TOPK_SPLIT_AT when the optional split graph finds no VRAM. The real Verifier runs through init(), run() and
// prepare(); the CUDA runtime is wrapped at the link (split_lend_complement_test's pattern), so this needs no GPU.
// The model is one QSA layer with placeholder weights: this checks which graph is captured, kept, destroyed and
// launched. It cannot check what a graph computes: qsa_topk_graph_test does that on a device.
// From Niko1221/Strata#12076 (b12babec, MIT), extended for this tree's doorbell variants, pinned graphs and error reports.
#include "strata/core/verify.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/shared_expert.hpp"
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#include "../../src/backends/cuda/runtime.hpp"
#endif

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

struct FakeCuda {
    uintptr_t next = 0x1000;             // handles: never dereferenced
    cudaError_t host_error = cudaSuccess;
    cudaError_t map_error = cudaSuccess;
    int host_frees = 0;
    bool capturing = false;
    cudaError_t last = cudaSuccess;      // the thread's error slot: a failed call leaves its error until it is read
    int fail = 0;                        // fail this many of the next instantiations ...
    cudaError_t fail_with = cudaErrorMemoryAllocation;   // ... with this
    int refused = 0;
    bool fail_sync = false;              // fail the next stream synchronization after a refused instantiation
    bool fail_destroy = false;           // fail the next destruction of an instantiated graph
    std::set<cudaGraph_t> graphs;
    std::set<cudaGraphExec_t> live;
    std::vector<cudaGraphExec_t> made, destroyed, launched;
    std::string misuse;

    template <class H> H handle() { return reinterpret_cast<H>(next += 16); }
} fake;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

}  // namespace

// ---- the wrapped runtime: memory is ordinary memory, streams and events complete at once, launches do nothing
extern "C" {
cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t __wrap_cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {   // a 128-SM Ada card
    *v = a == cudaDevAttrComputeCapabilityMajor ? 8 : a == cudaDevAttrComputeCapabilityMinor ? 9
         : a == cudaDevAttrMultiProcessorCount ? 128 : 1;
    return cudaSuccess;
}
cudaError_t __wrap_cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
cudaError_t __wrap_cudaGetDeviceProperties(cudaDeviceProp* p, int) {   // the same card
    *p = {};
    p->major = 8, p->minor = 9, p->multiProcessorCount = 128, p->warpSize = 32;
    p->maxThreadsPerBlock = 1024, p->maxThreadsPerMultiProcessor = 1536, p->sharedMemPerBlock = 49152;
    p->sharedMemPerBlockOptin = p->sharedMemPerMultiprocessor = 101376;
    p->l2CacheSize = 72 << 20;
    p->totalGlobalMem = 24ull << 30;
    return cudaSuccess;
}
cudaError_t __wrap_cudaGetDeviceProperties_v2(cudaDeviceProp* p, int d) { return __wrap_cudaGetDeviceProperties(p, d); }   // its CUDA 12 name
cudaError_t __wrap_cudaGetLastError() { const cudaError_t e = fake.last; fake.last = cudaSuccess; return e; }
cudaError_t __wrap_cudaPeekAtLastError() { return fake.last; }

cudaError_t __wrap_cudaMemGetInfo(size_t* f, size_t* t) { *f = 1ull << 30; *t = 24ull << 30; return cudaSuccess; }
cudaError_t __wrap_cudaMalloc(void** p, size_t n) {
    *p = std::calloc(1, n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned) {
    return fake.host_error != cudaSuccess ? fake.host_error : __wrap_cudaMalloc(p, n);
}
cudaError_t __wrap_cudaFreeHost(void* p) { if (p) ++fake.host_frees; std::free(p); return cudaSuccess; }
cudaError_t __wrap_cudaHostGetDevicePointer(void** d, void* h, unsigned) {
    if (fake.map_error != cudaSuccess) return fake.map_error;
    *d = h;
    return cudaSuccess;
}
cudaError_t __wrap_cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return cudaSuccess; }
cudaError_t __wrap_cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
cudaError_t __wrap_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }

cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = fake.handle<cudaStream_t>(); return cudaSuccess; }
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) {
    return fake.refused > 0 && std::exchange(fake.fail_sync, false) ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t __wrap_cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
cudaError_t __wrap_cudaEventCreate(cudaEvent_t* e) { *e = fake.handle<cudaEvent_t>(); return cudaSuccess; }
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return __wrap_cudaEventCreate(e); }
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t __wrap_cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaGetSymbolAddress(void** p, const void*) { *p = fake.handle<void*>(); return cudaSuccess; }
cudaError_t __wrap_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }

cudaError_t __wrap_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) {
    if (fake.capturing) fake.misuse = "a capture began inside another";
    fake.capturing = true;
    return cudaSuccess;
}
cudaError_t __wrap_cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
    if (!fake.capturing) fake.misuse = "a capture ended that had not begun";
    fake.capturing = false;
    fake.graphs.insert(*g = fake.handle<cudaGraph_t>());
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphDestroy(cudaGraph_t g) {
    if (!fake.graphs.erase(g)) fake.misuse = "a graph was destroyed twice";
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long) {
    if (!fake.graphs.count(g)) fake.misuse = "a destroyed graph was instantiated";
    if (fake.fail > 0) {
        --fake.fail;
        ++fake.refused;
        *e = reinterpret_cast<cudaGraphExec_t>(uintptr_t{1});   // unspecified after a failure: must not be kept
        return fake.last = fake.fail_with;
    }
    *e = fake.handle<cudaGraphExec_t>();
    fake.live.insert(*e);
    fake.made.push_back(*e);
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphUpload(cudaGraphExec_t e, cudaStream_t) {
    if (!fake.live.count(e)) fake.misuse = "a graph that does not exist was uploaded";
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t) {
    if (!fake.live.count(e)) fake.misuse = "a graph that does not exist was launched";
    fake.launched.push_back(e);
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphExecDestroy(cudaGraphExec_t e) {
    if (!fake.live.erase(e)) fake.misuse = "a graph that does not exist was destroyed";
    fake.destroyed.push_back(e);
    return std::exchange(fake.fail_destroy, false) ? cudaErrorUnknown : cudaSuccess;
}
}  // extern "C"

namespace {

namespace c = strata::core;
namespace k = strata::kernels;

constexpr int64_t kThreshold = 65536, kCells = 131072;
constexpr int64_t kShort = 100, kLong = 100000;

// What an eviction forgets about a graph has no accessor, and prelaunch() is for a layer split's previous stage:
// reach the private members through an explicit instantiation.
template <auto Bits, auto Launched, auto LaunchedNr, auto Prelaunch> struct Expose {
    friend auto& bits(c::Verifier& v) { return v.*Bits; }
    friend auto& launched(c::Verifier& v, bool doorbell) { return doorbell ? v.*LaunchedNr : v.*Launched; }
    friend bool prelaunch(c::Verifier& v, int T, const int32_t* tokens, int64_t pos0, std::string& err) {
        return (v.*Prelaunch)(T, tokens, pos0, err);
    }
};
auto& bits(c::Verifier& v);
auto& launched(c::Verifier& v, bool doorbell);
bool prelaunch(c::Verifier& v, int T, const int32_t* tokens, int64_t pos0, std::string& err);
template struct Expose<&c::Verifier::bp_state_, &c::Verifier::launched_, &c::Verifier::launched_nr_,
                       &c::Verifier::prelaunch>;

/// Device memory outside the verifier's own: distinct aligned addresses that only kernels would read or write.
template <class T> T* address(uintptr_t i) { return reinterpret_cast<T*>(i << 32); }

struct Rig {
    c::ModelGeometry g = c::kCompiledGeometry;
    c::WeightTable weights;
    c::QsaState state;
    c::SessionState session;
    c::VerifyHits hits;
    std::vector<int32_t> resident = std::vector<int32_t>(c::kCompiledGeometry.n_expert, 0);
    uint8_t* const device = address<uint8_t>(5);
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    strata::cuda_provider::DeviceProviders providers;
#endif
    c::Verifier ver;
    std::string err;

    c::WeightRef& weight(std::map<std::string, c::WeightRef>& table, const std::string& name, c::WeightKind kind) {
        c::WeightRef& w = table[name + ".weight"];
        w.data = device;
        w.kind = kind;
        return w;
    }

    explicit Rig(int max_t = 4, cudaError_t host_error = cudaSuccess, cudaError_t map_error = cudaSuccess) {
        fake = {};
        g.n_layers = 1;   // one QSA layer, its experts all in VRAM: the host has no layer to serve
        g.qsa_interval = 1;
        g.n_vocab = 64;
        auto& table = const_cast<std::map<std::string, c::WeightRef>&>(weights.all());
        for (const char* name : {"token_embd.weight", "output.weight"}) {   // a 4-bit K-quant's planes
            c::WeightRef& w = table[name];
            w.data = device;
            w.ne0 = g.n_embd;
            w.ne1 = g.n_vocab;
            w.code_bits = 4;
            w.group_elems = 32;
            w.act_kind = 1;
            w.codes_bytes = (uint64_t) (g.n_embd * g.n_vocab / 2);
            w.scales_bytes = (uint64_t) (g.n_embd / 32 * g.n_vocab) * sizeof(float);
            w.bytes = w.codes_bytes + w.scales_bytes;
        }
        for (const char* name : {"output_hc_down", "output_hc_up", "blk.0.hc_attn_down", "blk.0.hc_attn_up",
                                 "blk.0.hc_attn_inject", "blk.0.hc_ffn_down", "blk.0.hc_ffn_up", "blk.0.hc_ffn_inject",
                                 "blk.0.attn_gate", "blk.0.indexer.q_proj", "blk.0.indexer.k_proj", "blk.0.ffn_gate_inp",
                                 "blk.0.ffn_gate_inp_shexp"})
            weight(table, name, c::WeightKind::Bf16InF32);
        for (const char* name : {"output_hc_norm", "blk.0.hc_attn_norm", "blk.0.hc_ffn_norm", "blk.0.attn_q_norm",
                                 "blk.0.attn_k_norm", "blk.0.indexer.q_norm", "blk.0.indexer.k_norm"})
            weight(table, name, c::WeightKind::F32);
        for (const char* name : {"blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_v", "blk.0.attn_output",
                                 "blk.0.ffn_gate_shexp", "blk.0.ffn_up_shexp", "blk.0.ffn_down_shexp"}) {
            c::WeightRef& w = weight(table, name, c::WeightKind::Verbatim);
            w.native_data = w.native_q8_1 = device;
            w.native_type = 8;   // Q8_0
        }
        c::block_buffers_init(g, address<void>(9), session.block);
        state.max_cells = kCells;
        state.k_pool = address<uint16_t>(6);
        state.v_pool = address<uint16_t>(7);
        state.page_table = address<int32_t>(8);
        state.idx_tail = address<float>(1);
        state.idx_dead = address<float>(2);
        state.idx_pooled = address<float>(3);
        state.idx_block_pos = address<int32_t>(4);
        session.max_cells = kCells;
        session.qsa_states = &state;
        session.k = g.n_expert_used;
        hits.d_res = hits.h_res = resident.data();
        hits.cache_base = device;
        hits.n_slots = hits.blob = 1;
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
        check(providers.initialize(1, true, strata::cuda_provider::read_startup(), {}, CUDART_VERSION), "the card has a provider");
        ver.bind_providers(providers);
#endif
        fake.host_error = host_error;
        fake.map_error = map_error;
        const bool ok = ver.init(weights, g, session, hits, nullptr, max_t, err);
        if (host_error != cudaSuccess || map_error != cudaSuccess) {
            check(!ok, "a mandatory staging failure stops init");
            return;
        }
        if (!ok) {
            std::fprintf(stderr, "init: %s\n", err.c_str());
            std::exit(1);
        }
    }

    /// After every call: `ok` as the verifier returned it, and nothing left half done.
    bool settled(bool ok) {
        check(fake.misuse.empty(), fake.misuse.c_str());
        check(!fake.capturing && fake.graphs.empty(), "every capture ended and its graph was destroyed");
        check(fake.last == cudaSuccess || fake.fail_with != cudaErrorMemoryAllocation,
              "running out of VRAM leaves no error pending for the next kernel launch to read");
        return ok;
    }
    void need(bool ok, const char* call, int T, int64_t pos0) {
        if (ok) return;
        std::fprintf(stderr, "%s(T=%d, pos0=%lld): %s\n", call, T, (long long) pos0, err.c_str());
        std::exit(1);
    }

    bool run(int T, int64_t pos0) {
        const int32_t tokens[8] = {};
        int32_t out[8] = {};
        err.clear();
        return settled(ver.run(T, tokens, pos0, nullptr, nullptr, out, err));
    }
    /// The graph one window launched.
    cudaGraphExec_t window(int T, int64_t pos0) {
        const size_t before = fake.launched.size();
        need(run(T, pos0), "run", T, pos0);
        check(fake.launched.size() == before + 1, "a window launches one graph");
        return fake.launched.back();
    }

    /// A tree window: the root and T - 1 children.
    bool run_tree(int T) {
        strata::spec::TreePlan tree;
        tree.T = T;
        tree.parent[0] = -1;
        for (int u = 1; u < T; ++u) tree.depth[u] = tree.anc_mask[u] = 1;
        int32_t out[8] = {};
        err.clear();
        return settled(ver.run_tree(T, tree, kShort, nullptr, nullptr, out, err));
    }
    cudaGraphExec_t tree_window(int T) {
        need(run_tree(T), "run_tree", T, kShort);
        return fake.launched.back();
    }

    /// prepare(): the capture alone, so the doorbell variant needs no host thread to serve its layer.
    bool prepare(int T, int64_t pos0, bool& no_vram) {
        err.clear();
        return settled(ver.prepare(T, no_vram, err, pos0));
    }
    cudaGraphExec_t prepared(int T, int64_t pos0) {
        const size_t made = fake.made.size();
        bool no_vram = true;
        need(prepare(T, pos0, no_vram), "prepare", T, pos0);
        check(!no_vram && fake.made.size() == made + 1, "prepare() captures one graph");
        return fake.made.back();
    }

    /// An expert out of VRAM: the windows take the doorbell graphs (exec_nr_), in both banks.
    void doorbell(bool on) { resident[0] = on ? -1 : 0; }
};

using Execs = std::vector<cudaGraphExec_t>;
bool alive(cudaGraphExec_t e) { return fake.live.count(e) != 0; }

// The setup itself: with VRAM for both, each side of the threshold keeps a graph of its own.
void both_graphs_fit() {
    Rig r;
    const auto ordinary = r.window(1, kShort), split = r.window(1, kLong);
    check(split != ordinary, "a long context captures a second graph");
    const size_t made = fake.made.size();
    check(r.window(1, kShort) == ordinary && r.window(1, kLong) == split, "both graphs are launched again");
    check(r.window(1, kThreshold - 2) == ordinary && r.window(1, kThreshold - 1) == split, "the threshold is exact");
    check(fake.made.size() == made && fake.destroyed.empty(), "no recapture and nothing freed");
}

// A long window whose split graph finds no VRAM: a split graph of another width is dropped with the option, the ordinary
// ones stay, and the window's own width is captured in the same call when the ordinary bank does not have it yet.
void only_split_graphs_dropped() {
    for (const bool captured : {false, true}) {
        Rig r;
        const auto one = r.window(1, kShort), before = captured ? r.window(2, kShort) : nullptr, split = r.window(1, kLong);
        fake.fail = 1;
        const auto two = r.window(2, kLong);
        const size_t made = fake.made.size();
        check(captured ? two == before : two != one, "the ordinary graph of that width runs");
        check(fake.destroyed == Execs{split}, "only the split graph is freed");
        check(r.window(1, kLong) == one && r.window(1, kShort) == one && r.window(2, kShort) == two, "the ordinary graphs stay");
        check(r.window(2, kLong) == two && fake.refused == 1 && fake.made.size() == made, "the split graph is not tried again");
    }
}

// --lookup-max-t captures through prepare(): the same fallback, and the size is not reported as without VRAM.
void prepare_falls_back() {
    Rig r;
    const auto one = r.window(1, kShort);
    fake.fail = 1;
    const auto two = r.prepared(2, kLong);
    check(fake.refused == 1, "prepare() tried the graph that run() would launch at this position");
    check(r.window(2, kLong) == two && r.window(1, kShort) == one && fake.destroyed.empty(), "the prepared graph runs");
}

// The other way round: an ordinary graph needs the VRAM a split graph holds, with and without ordinary ones to spare.
// A split graph of the width being captured is a different graph and goes too.
void split_graphs_give_way() {
    for (const bool warm : {false, true})
        for (const int width : {1, 2}) {
            Rig r;
            const auto one = warm ? r.window(1, kShort) : nullptr, split = r.window(width, kLong);
            fake.fail = 1;
            const auto two = r.window(2, kShort);
            check(two != split && alive(two), "the short request runs");
            check(fake.destroyed == Execs{split}, "the split graph is freed for it, no ordinary one");
            check(!warm || r.window(1, kShort) == one, "the other ordinary graph stays");
            check(r.window(width, kLong) != split && r.window(2, kShort) == two, "both sides of the threshold go on");
        }
}

// Both residency variants (exec_ and exec_nr_): only the split graphs of the variant being captured give way.
void each_variant_frees_its_own() {
    for (const bool doorbell : {false, true}) {
        Rig r;
        r.doorbell(!doorbell);
        const auto other_split = r.prepared(3, kLong), other = r.prepared(1, kShort);
        r.doorbell(doorbell);
        const auto one = r.prepared(1, kShort), split = r.prepared(1, kLong);
        fake.fail = 1;
        const auto two = r.prepared(2, kShort);
        check(fake.destroyed == Execs{split}, "the split graph of this variant is freed");
        fake.fail = 1;
        const auto three = r.prepared(3, kShort);
        check(fake.destroyed == Execs({split, two}), "without one, an ordinary graph of this variant goes");
        check(alive(one) && alive(three) && alive(other) && alive(other_split), "the other variant keeps its graphs");
    }
}

// One refusal after another: the split graphs go first, the widest first, then the ordinary ones, and then it ends. A long
// window's own split graph is tried once, then the bank is dropped and the ordinary graph has the same end.
void retries_are_bounded() {
    const struct { int64_t pos0; int refusals, attempts; } cases[] = {{kShort, 2, 2}, {kShort, 3, 3}, {kShort, 1000, 4}, {kLong, 1000, 3}};
    for (const auto& [pos0, refusals, attempts] : cases) {
        Rig r;
        const auto one = r.window(1, kShort), split1 = r.window(1, kLong), split3 = r.window(3, kLong);
        fake.fail = refusals;
        check(r.run(2, pos0) == (refusals < 1000), "the window runs once its graph fits");
        check(fake.refused == attempts, "one attempt, and one more per freed graph");
        Execs freed = pos0 == kLong ? Execs{split1, split3} : Execs{split3, split1};
        if (refusals > 2) freed.push_back(one);
        check(fake.destroyed == freed, "the order of eviction");
        check(refusals < 1000 || r.err.find("instantiate: ") != std::string::npos, "the window reports the failure");
        fake.fail = 0;
        r.window(2, kShort);
        r.window(2, kLong);
    }
}

// A prelaunched window's width stays in both banks; without another split graph the ordinary bank is asked.
void prelaunched_width_is_protected() {
    for (const bool spare : {false, true}) {
        Rig r;
        const auto one = r.window(1, kShort), three = r.window(3, kShort), split1 = r.window(1, kLong);
        const auto split2 = spare ? r.window(2, kLong) : nullptr;
        const int32_t token = 0;
        check(prelaunch(r.ver, 1, &token, kShort, r.err), "the window is prelaunched");
        fake.fail = 1;
        const auto two = r.prepared(2, kShort);
        check(fake.destroyed == Execs{spare ? split2 : three}, "the freed graph has another width");
        fake.fail = 1000;
        bool no_vram = false;
        check(!r.prepare(4, kShort, no_vram) && no_vram, "prepare() says that the size has no VRAM");
        check(alive(one) && alive(split1) && !alive(two), "the prelaunched width is never freed");
        fake.fail = 0;
        const size_t launched = fake.launched.size();
        check(r.run(1, kShort) && fake.launched.size() == launched, "the prelaunched window is served, not launched again");
    }
}

// capture_all() wants every width at once, and pins them for the pipelined windows: neither it nor a later capture
// frees a graph, a split one included.
void pinned_graphs_free_nothing() {
    Rig r;
    const auto one = r.window(1, kShort), split = r.window(1, kLong);
    fake.fail = 1;
    check(!r.ver.capture_all(r.err) && fake.refused == 1, "capture_all() reports the failure after one attempt");
    check(fake.destroyed.empty() && alive(one) && alive(split), "nothing is freed for it");
    check(r.ver.capture_all(r.err), "capture_all() completes with VRAM");
    r.tree_window(3);   // (the tree's commit graph, so that the next failure is a window's)
    fake.fail = 1;
    check(!r.run_tree(4) && fake.refused == 2, "a tree window without VRAM fails after one attempt");
    check(fake.destroyed.empty() && alive(split), "nothing is freed once the graphs are pinned");
}

// Tree windows are captured in the ordinary bank: they take a split graph's VRAM and are not freed themselves.
void tree_graphs_stay() {
    Rig r;
    const auto one = r.window(1, kShort), split = r.window(1, kLong), tree3 = r.tree_window(3);
    fake.fail = 1;
    const auto tree4 = r.tree_window(4);
    check(fake.destroyed == Execs{split}, "a tree window frees the split graph");
    fake.fail = 1000;
    check(!r.run(2, kShort), "a linear window without VRAM fails");
    check(fake.destroyed == Execs({split, one}) && alive(tree3) && alive(tree4), "no tree graph is freed for it");
}

// A stream that cannot be synchronized may still run the graph: nothing is freed. A failed destruction loses one handle,
// which is not used again. Either way the window reports it and makes no retry.
void failed_eviction_is_reported() {
    for (const bool sync : {false, true}) {
        Rig r;
        const auto one = r.window(1, kShort), split = r.window(1, kLong);
        fake.fail = 1;
        (sync ? fake.fail_sync : fake.fail_destroy) = true;
        const char* what = sync ? "synchronizing before window graph eviction" : "destroying evicted window graph";
        check(!r.run(2, kShort) && r.err.find(what) != std::string::npos && fake.refused == 1, "the failed eviction is reported");
        check(fake.destroyed == (sync ? Execs{} : Execs{split}), "what was freed");
        check((r.window(1, kLong) == split) == sync && r.window(1, kShort) == one, "both sides of the threshold go on");
    }
}

// The bit-plane head and first-launch records follow the graph that was freed, not the one being captured.
void records_follow_the_freed_graph() {
    for (const bool doorbell : {false, true}) {
        Rig r;
        r.doorbell(doorbell);
        const std::pair<int, int> graphs[] = {{0, 1}, {0, 2}, {1, 1}, {1, 2}};   // bank, width
        for (const auto& [bank, T] : graphs) {
            r.prepared(T, bank ? kLong : kShort);
            bits(r.ver).record_solo(false, doorbell, bank, T, true);
            launched(r.ver, doorbell)[bank][T] = true;
        }
        fake.fail = 1;
        r.prepared(3, kShort);
        for (const auto& [bank, T] : graphs) {
            const bool kept = bank == 0 || T == 1;
            check(bits(r.ver).solo.get(doorbell, bank, T) == kept, "only the freed graph's bit-plane record is cleared");
            check(launched(r.ver, doorbell)[bank][T] == kept, "only the freed graph's first launch is cold again");
        }
    }
}

// An error that is not about memory ends the window, as for any graph: no silent fallback, no graph freed.
void other_errors_are_reported() {
    Rig r;
    const auto one = r.window(1, kShort);
    fake.fail = 1;
    fake.fail_with = cudaErrorInvalidValue;
    check(!r.run(1, kLong) && !r.err.empty() && fake.refused == 1, "the window reports the failure after one attempt");
    check(alive(one) && fake.destroyed.empty(), "the ordinary graph is untouched");
    const auto split = r.window(1, kLong);
    fake.fail = 1;
    check(!r.run(2, kShort) && !r.err.empty() && fake.refused == 2, "an ordinary window reports it after one attempt too");
    check(alive(one) && alive(split) && fake.destroyed.empty(), "no split graph is freed for it");
}

void staging_errors() {
    {
        Rig r(4, cudaErrorMemoryAllocation);
        check(r.err.find("host_alloc_guarded") != std::string::npos &&
              r.err.find("mapped staging allocation failed [pinned-memory-exhausted]") != std::string::npos,
              "host OOM retains the pin hint");
        check(fake.host_frees == 0, "failed allocation has no host buffer to release");
    }
    {
        Rig r(4, cudaSuccess, cudaErrorInvalidValue);
        check(r.err.find("cudaHostGetDevicePointer") != std::string::npos &&
              r.err.find("tok") != std::string::npos && r.err.find("16 bytes") != std::string::npos &&
              r.err.find("code " + std::to_string((int) cudaErrorInvalidValue)) != std::string::npos,
              "name the first buffer, size and mapping failure");
        check(r.err.find("[pinned-memory-exhausted]") == std::string::npos &&
              r.err.find("mapped staging") == std::string::npos, "mapping failure is not pin exhaustion");
        check(fake.host_frees == 1, "release the host buffer before returning to a caller that can fall back");
    }
    check(fake.host_frees == 1, "the verifier destructor must not release the same buffer again");
}

// Without the option there is one graph per width and the usual eviction, whatever the context.
void off_by_default() {
    unsetenv("STRATA_TOPK_SPLIT_AT");
    Rig r;
    const auto one = r.window(1, kShort);
    check(r.window(1, kLong) == one, "one graph for every context");
    fake.fail = 1;
    const auto two = r.window(2, kLong);
    check(alive(two) && fake.destroyed == Execs{one}, "a new width evicts another as before");
}

// STRATA_SELECT_LONG keeps its own graphs in the second bank. They are not optional: each bank evicts its own.
// (The switch is read once a process, so this runs as a test of its own.)
void select_long_is_unchanged() {
    Rig r;
    const auto one = r.window(1, kShort), wide = r.window(1, kLong);
    check(one != wide, "a long context has a graph of its own");
    fake.fail = 1;
    const auto two = r.window(2, kShort);
    check(fake.destroyed == Execs{one} && alive(wide), "a short window evicts a short one");
    fake.fail = 1;
    r.window(2, kLong);
    check(fake.destroyed == Execs({one, wide}) && alive(two), "a long window evicts a long one");
}

}  // namespace

int main(int argc, char** argv) {
    for (const char* name : {"STRATA_TOPK_SPLIT", "STRATA_TOPK_OLD", "STRATA_SELECT_LONG", "STRATA_Q4_OPT",
                             "STRATA_GRAPH_PRIO", "STRATA_TAP_FILE", "STRATA_EXP_MODE", "STRATA_EMULATE_CC"})
        unsetenv(name);
    // the decode path generate sets up for a GGUF model
    for (void (*enable)(bool) : {k::gr_set_fp32_activations, k::gr_set_native_mmvf, c::layer_set_fused_gr,
                                 c::layer_set_native_bf16, k::shared_expert_set_native_bf16,
                                 k::native_moe_combine_set_enabled, k::native_gdn_set_enabled, k::native_router_set_enabled,
                                 k::native_qsa_set_enabled, k::native_qsa_indexer_set_enabled, k::native_rope_set_enabled})
        enable(true);
    setenv("STRATA_TOPK_SPLIT_AT", std::to_string(kThreshold).c_str(), 1);
    if (argc > 1 && std::strcmp(argv[1], "--select-long") == 0) {
        setenv("STRATA_SELECT_LONG", "1", 1);
        select_long_is_unchanged();
    } else {
        for (void (*test)() : {staging_errors, both_graphs_fit, only_split_graphs_dropped, prepare_falls_back,
                               split_graphs_give_way, each_variant_frees_its_own, retries_are_bounded,
                               prelaunched_width_is_protected, pinned_graphs_free_nothing, tree_graphs_stay,
                               failed_eviction_is_reported, records_follow_the_freed_graph, other_errors_are_reported,
                               off_by_default})
            test();
    }
    std::puts("qsa_topk_fallback_test: PASS");
    return 0;
}
