// SPDX-License-Identifier: MIT
#include "strata/tp/comm.hpp"
#include "tundra/parallel/transport.hpp"
#include <cstdlib>
namespace strata::tp {
static __global__ void posted_probe(Word* remote, Word value) {
    *reinterpret_cast<volatile Word*>(remote) = value;
    __threadfence_system();
}

// Do not issue a collective on a partial mesh. A false result means use the
// existing single-device path. CUDA runtime faults propagate instead of retrying
// in a potentially poisoned context. Probe storage: one device word per rank.
bool connect(int ranks, Word* const* scratch) {
    constexpr int ids[] = {0,1,2,3};
    return connect_devices(ranks,ids,scratch);
}

bool connect_devices(int ranks, const int* devices, Word* const* scratch) {
    Restore restore;
    if (auto* off=std::getenv("TUNDRA_MGPU_FORCE_HOST"); ranks>1 && off && std::atoi(off)) return false;
    if (!devices || !scratch || (ranks != 1 && ranks != 2 && ranks != 4)) return false;
    for (int i = 0; i < ranks; ++i) for (int j = 0; j < ranks; ++j) if (i != j) {
        const int a=devices[i], b=devices[j];
        if (a==b || !scratch[i] || !scratch[j]) return false;
        int can = 0;
        check(cudaDeviceCanAccessPeer(&can, a, b), "peer capability");
        if (!can) return false;
        check(cudaSetDevice(a), "probe source");
        cudaPointerAttributes peer{};
        check(cudaPointerGetAttributes(&peer,scratch[j]),"probe peer mapping");
        if (!peer.devicePointer) {
            auto status = cudaDeviceEnablePeerAccess(b, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else check(status, "peer enable");
        }
        const Word magic = 0xa7150123fedc0000ULL | (a << 8) | b;
        Word got = 0;
        check(cudaMemcpy(scratch[i], &magic, sizeof(Word), cudaMemcpyHostToDevice), "probe seed");
        check(cudaMemcpyPeer(scratch[j], b, scratch[i], a, sizeof(Word)), "probe DMA");
        check(cudaSetDevice(b), "probe destination");
        check(cudaMemcpy(&got, scratch[j], sizeof(Word), cudaMemcpyDeviceToHost), "probe DMA result");
        if (got != magic) return false;
        check(cudaSetDevice(a), "probe source");
        posted_probe<<<1, 1>>>(scratch[j], ~magic);
        check(cudaDeviceSynchronize(), "posted write");
        check(cudaSetDevice(b), "probe destination");
        check(cudaMemcpy(&got, scratch[j], sizeof(Word), cudaMemcpyDeviceToHost), "posted result");
        if (got != ~magic) return false;
    }
    return true;
}

void Worker::open(int device) {
    if (rank >= 0) throw std::logic_error("TP worker already open");
    check(cudaSetDevice(device),"select TP rank");
    rank = device;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"TP stream");
    check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"TP ready");
    check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming),"TP done");
    check(cudaEventCreateWithFlags(&last_collective_done,cudaEventDisableTiming),"TP collective fence");
}

Worker::~Worker() {
    if (rank<0) return;
    int prev=0;
    cudaGetDevice(&prev);
    cudaSetDevice(rank);
    if (stream) cudaStreamDestroy(stream);
    if (ready) cudaEventDestroy(ready);
    if (done) cudaEventDestroy(done);
    if (last_collective_done) cudaEventDestroy(last_collective_done);
    cudaSetDevice(prev);
}

Graph::~Graph() { reset(); }
void Graph::reset() noexcept {
    if (!exec_) return;
    int prev=0;
    cudaGetDevice(&prev);
    cudaSetDevice(rank_);
    cudaGraphExecDestroy(exec_);
    exec_=nullptr;
    rank_=-1;
    cudaSetDevice(prev);
}
void Graph::instantiate(cudaGraph_t graph) {
    if (exec_) throw std::logic_error("TP graph already instantiated");
    check(cudaGetDevice(&rank_),"TP graph rank");
    check(cudaGraphInstantiate(&exec_,graph,0),"TP instantiate");
}
void Graph::replay(cudaStream_t stream) const {
    if (!exec_) throw std::logic_error("empty TP graph");
    Restore restore;
    check(cudaSetDevice(rank_),"TP replay device");
    check(cudaGraphLaunch(exec_,stream),"TP graph replay");
}

void all_gather(int ranks, void* const* data, size_t bytes, cudaStream_t* streams, cudaEvent_t* ready) {
    if ((ranks!=2 && ranks!=4) || !bytes || bytes>size_t(-1)/ranks || !data || !streams || !ready)
        throw std::invalid_argument("invalid TP gather");
    Restore restore;
    int devices[4]{};
    for (int r=0;r<ranks;++r) devices[r]=stream_device(streams[r]);
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather rank");
        check(cudaEventRecord(ready[r],streams[r]),"TP shard ready");
    }
    // Pull on each receiver's stream, after its previous use of the destination.
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather receiver");
        for (int k=1; k<ranks; ++k) {
            int src=(r+k)%ranks;
            check(cudaStreamWaitEvent(streams[r],ready[src],0),"TP wait shard");
            check(cudaMemcpyAsync(static_cast<char*>(data[r])+src*bytes,
                static_cast<char*>(data[src])+src*bytes,bytes,cudaMemcpyDeviceToDevice,streams[r]),"TP gather");
        }
    }
    // All readers must be done before a source can overwrite its local shard.
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather fence");
        check(cudaEventRecord(ready[r],streams[r]),"TP read complete");
    }
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather join");
        for (int g=0; g<ranks; ++g) if (g!=r)
            check(cudaStreamWaitEvent(streams[r],ready[g],0),"TP wait readers");
    }
}
} // namespace strata::tp

namespace tundra::mgpu {
using strata::tp::Word;
using strata::tp::check;

static __global__ void write_pattern(Word* target, Word magic) {
    reinterpret_cast<volatile Word*>(target)[threadIdx.x] = magic ^ threadIdx.x;
    __threadfence_system();
}

Probe probe(int ranks, const int* devices, TransportConfig config) {
    if (!devices || ranks < 2 || ranks > 4) throw std::invalid_argument("invalid device group");
    strata::tp::Restore restore;
    const char* env = std::getenv("TUNDRA_MGPU_FORCE_HOST");
    const bool off = (env && std::atoi(env)) || config.force_p2p_off ||
                     config.policy == BackendPolicy::MappedHostSpin ||
                     config.policy == BackendPolicy::HostStagedDma;
    Probe result{};
    result.spin = config.allow_spin_kernels && config.policy != BackendPolicy::HostStagedDma;
    bool mapped = true;
    for (int i = 0; i < ranks; ++i) {
        for (int j = 0; j < i; ++j)
            if (devices[i] == devices[j]) throw std::invalid_argument("duplicate GPU");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,devices[i]),"transport device");
        if (!prop.canMapHostMemory) mapped = false;
        if (prop.kernelExecTimeoutEnabled || !prop.unifiedAddressing) result.spin = false;
#ifdef _WIN32
        if (!prop.tccDriver) result.spin = false;
#endif
    }
    if (auto* p = std::getenv("TUNDRA_MGPU_NO_SPIN"); p && std::atoi(p)) result.spin = false;
    // A missing peer link still permits a host inbox on capable devices.
    const auto host_link = [&] {
        result.spin = result.spin && mapped;
        return result;
    };
    if (off) return host_link();
    // Always verify the mapping in this process, including already-enabled links.
    struct Scratch {
        int device{};
        Word* ptr{};
        ~Scratch() { if (ptr) { cudaSetDevice(device); cudaFree(ptr); } }
    } tmp[4];
    Word host[256]{};
    for (int i = 0; i < ranks; ++i) {
        check(cudaSetDevice(tmp[i].device = devices[i]),"probe device");
        check(cudaMalloc(&tmp[i].ptr,sizeof(host)),"probe buffer");
    }
    auto direction = [&](int i, int j) {
        int a = devices[i], b = devices[j], can = 0;
        ++result.peer_calls;
        if (cudaDeviceCanAccessPeer(&can,a,b) != cudaSuccess || !can) return false;
        check(cudaSetDevice(a),"probe source");
        // Multiple stage groups may share a peer mapping. As in
        // connect_devices, skip a redundant enable but still test the link.
        cudaPointerAttributes peer{};
        if (cudaPointerGetAttributes(&peer,tmp[j].ptr) != cudaSuccess) return false;
        if (!peer.devicePointer) {
            ++result.peer_calls;
            const auto rc = cudaDeviceEnablePeerAccess(b,0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else if (rc != cudaSuccess) return false;
        }
        const Word magic = 0x69e8f20a44bb0000ULL | (i << 8) | j;
        for (int k=0;k<256;++k) host[k]=magic^k;
        check(cudaMemcpy(tmp[i].ptr,host,sizeof(host),cudaMemcpyHostToDevice),"seed");
        ++result.peer_calls;
        if (cudaMemcpyPeer(tmp[j].ptr,b,tmp[i].ptr,a,sizeof(host)) != cudaSuccess) return false;
        for (int threads : {0,1,256}) {
            const Word value = magic ^ (Word(threads)<<32);
            if (threads) {
                check(cudaSetDevice(a),"posted source");
                write_pattern<<<1,threads>>>(tmp[j].ptr,value);
                if (cudaDeviceSynchronize() != cudaSuccess) return false;
            }
            check(cudaSetDevice(b),"readback");
            int n = threads ? threads : 256;
            if (cudaMemcpy(host,tmp[j].ptr,n*sizeof(Word),cudaMemcpyDeviceToHost)!=cudaSuccess)
                return false;
            for (int k=0;k<n;++k) if (host[k]!=(value^k)) return false;
        }
        return true;
    };
    for (int i=0;i<ranks;++i) for (int j=0;j<ranks;++j) if (i!=j) {
        if (!direction(i,j)) {
            (void)cudaGetLastError();
            return host_link();
        }
        ++result.verified;
    }
    result.peer = true;
    return result;
}
} // namespace tundra::mgpu
