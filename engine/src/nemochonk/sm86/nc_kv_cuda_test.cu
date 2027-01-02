// SPDX-License-Identifier: MIT
#include "nc_mqa_fast_sm86.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

using namespace strata::nemochonk;
using B = __nv_bfloat16;
namespace {
void check(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); std::abort(); }
}
void cuda_check(cudaError_t rc) { check(rc == cudaSuccess, cudaGetErrorString(rc)); }
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) {
        cuda_check(cudaMallocManaged(&p, n * sizeof(T)));
        std::fill_n(p, n, T{});
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
void extended() {
    constexpr int n=257, d=256;
    const NcKvExtConfig cfg{6,4,128};
    nc_kv::State a;
    a.cfg=cfg;
    a.ring=n;
    Buffer<B> k(n*d),v(n*d),ek(n*d),ev(n*d),idx(n*128),q(16*d),out(16*d);
    Buffer<uint8_t> pk(cfg.tile(6)),pv(cfg.tile(4)),kc(cfg.tile(6)),vc(cfg.tile(4));
    Buffer<float> partial(16*32*d),stats(16*32*2);
    Buffer<int> sel(2);
    Buffer<B> iq(4*128),weights(4);
    Buffer<float> scores(n);
    std::fill_n(iq.p,4*128,B(1.f));
    std::fill_n(weights.p,4,B(1.f));
    std::fill_n(v.p,n*d,B(1.f));
    std::fill_n(v.p+256*d,d,B(3.f));
    std::fill_n(idx.p,128,B(5.f));
    std::fill_n(idx.p+256*128,128,B(7.f));
    a.ek=ek.p; a.ev=ev.p; a.pk=pk.p; a.pv=pv.p;
    cuda_check(nc_kv::init_encoder());
    nc_kv::prepare(a,k.p,v.p,0,n);
    cuda_check(nc_kv::retain(a,kc.p,vc.p,n));
    nc_dsa_indexer_topk(iq.p,weights.p,idx.p,scores.p,sel.p,256,1,4,128,2,nullptr,
                        nullptr,n,false,nc_sidecar_type(NcKvType::KVarN,cfg));
    sm86::mqa::attention(NcKvType::KVarN,a,q.p,kc.p,vc.p,sel.p,2,256,1,out.p,partial.p,stats.p);
    cuda_check(cudaDeviceSynchronize());
    check(nc_sidecar_type(NcKvType::KVarN)==NcKvType::BF16,"index format");
    check(std::min(sel.p[0],sel.p[1])==0 && std::max(sel.p[0],sel.p[1])==256,"BF16 index top-2");
    for (int i=0;i<16*d;++i) check(std::fabs(float(out.p[i])-2.f)<.02f,"KVarN with PT");
    std::puts("PASS SM86 K6V4 + PT128 split attention and BF16 index isolation");
}

void native() {
    constexpr int d = 128, n = 11, pos = 7, cap = pos + n + 1;
    Buffer<B> raw(n * d), temp(n * d), w(d), bias(d), direct(cap * d), legacy(cap * d);
    for (int i = 0; i < n * d; ++i) raw.p[i] = B(std::sin(i * .003f));
    std::fill_n(w.p, d, B(1.f));
    nc_layernorm_bf16(raw.p, w.p, bias.p, temp.p, n, d, 1.e-5f, nullptr);
    nc_idx_k_cache_append(temp.p, legacy.p, pos, n, d, nullptr);
    nc_layernorm_bf16(raw.p, w.p, bias.p, direct.p + pos * d, n, d, 1.e-5f, nullptr);
    cuda_check(cudaDeviceSynchronize());
    check(!std::memcmp(legacy.p, direct.p, cap * d * sizeof(B)), "BF16 direct index vs copy");
    std::puts("PASS BF16 direct index (bitwise, prefix and suffix guards)");
}

template<NcKvType fmt> __global__ void compare_loads(const void* cache, float* scalar, float* vec) {
    const int i = blockIdx.x * 256 + threadIdx.x * 8;
    float a[8];
    sm86::mqa::load8<fmt>(cache, blockIdx.x, threadIdx.x, a);
    for (int j = 0; j < 8; ++j) {
        scalar[i + j] = nc_kv::load<fmt>(cache, i + j);
        vec[i + j] = a[j];
    }
}

template<NcKvType fmt> void codec() {
    constexpr int n = 7, d = 256;
    Buffer<B> x(n * d);
    Buffer<uint8_t> bytes(n * nc_kv_row_bytes(d, fmt));
    Buffer<float> scalar(n * d), vec(n * d);
    for (int i = d; i < n * d; ++i) x.p[i] = B(9.f * std::sin(i * .037f));
    x.p[0] = B(std::numeric_limits<float>::quiet_NaN());
    x.p[32] = B(std::numeric_limits<float>::infinity());
    x.p[64] = B(-std::numeric_limits<float>::infinity());
    for (int i : {1, 33, 65}) x.p[i] = B(2.f);
    x.p[96] = B(1.e20f);
    x.p[128] = B(-1.e20f);
    nc_kv::append(fmt, x.p, nullptr, bytes.p, nullptr, 0, n, d, nullptr);
    compare_loads<fmt><<<n, 32>>>(bytes.p, scalar.p, vec.p);
    cuda_check(cudaDeviceSynchronize());
    check(!std::memcmp(vec.p, scalar.p, n * d * sizeof(float)), "load8 vs scalar, all lanes");
    for (int i = 0; i < n * d; ++i) check(std::isfinite(vec.p[i]), "finite scale");
    check(vec.p[96] > 0 && vec.p[128] < 0, "finite saturation with sign");
    if constexpr (fmt != NcKvType::FP8) {
        for (int i : {0, 32, 64})
            check(vec.p[i] == 0.f && std::fabs(vec.p[i + 1] - 2.f) < .001f, "isolated NaN/Inf");
    }
}

template<NcKvType fmt> void packed() {
    codec<fmt>();
    constexpr int d = 256, ix = 128, h = 4, n = 11, cap = n + 2, splits = 8;
    Buffer<B> k(n * d), v(n * d), q(n * d * h), ik(n * ix), iq(ix), w(1), out(n * d * h);
    Buffer<B> kc(cap * nc_kv_row_bytes(d, fmt) / 2), vc(cap * nc_kv_row_bytes(d, fmt) / 2);
    Buffer<B> ic(cap * nc_kv_row_bytes(ix, fmt) / 2);
    Buffer<float> partial(splits * h * d), stats(splits * h * 2), scores(cap);
    Buffer<int> live(1), top(2);
    for (int t = 0; t < n; ++t) {
        std::fill_n(v.p + t * d, d, B(float(t + 1)));
        std::fill_n(ik.p + t * ix, ix, B(float(t + 1)));
    }
    std::fill_n(iq.p, ix, B(1.f));
    *w.p = B(1.f);
    cudaStream_t s;
    cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const auto append = [&](int count, const int* pos) {
        nc_kv::append(fmt, k.p, v.p, kc.p, vc.p, 0, count, d, s, pos);
        nc_kv::append(fmt, ik.p, nullptr, ic.p, nullptr, 0, count, ix, s, pos);
    };
    // Zero Q makes the output a causal average. The workspace only fits
    // one split-decode token, so this also guards the long prefill path.
    append(n, nullptr);
    sm86::mqa::packed<fmt>(q.p, kc.p, vc.p, nullptr, 2, out.p, partial.p, stats.p, 0, n, h, s, nullptr, splits);
    cuda_check(cudaStreamSynchronize(s));
    for (int i = 0; i < n * d * h; ++i)
        check(std::fabs(float(out.p[i]) - (1.f + .5f * (i / (d * h)))) < .04f, "causal prefill");

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    append(1, live.p);
    nc_dsa_indexer_topk(iq.p, w.p, ic.p, scores.p, top.p, 0, 1, 1, ix, 2, s, live.p, cap, false, fmt);
    sm86::mqa::packed<fmt>(q.p, kc.p, vc.p, top.p, 2, out.p, partial.p, stats.p, 0, 1, h, s, live.p, splits);
    cuda_check(cudaStreamEndCapture(s, &graph));
    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int pos = n; pos < cap; ++pos) {
        *live.p = pos;
        std::fill_n(ik.p, ix, B(float(pos + 1)));
        std::fill_n(v.p, d, B(float(pos + 1)));
        cuda_check(cudaGraphLaunch(exec, s));
        cuda_check(cudaStreamSynchronize(s));
        check(std::min(top.p[0], top.p[1]) == pos - 1 && std::max(top.p[0], top.p[1]) == pos, "live top-2");
        for (int i = 0; i < h * d; ++i) check(std::fabs(float(out.p[i]) - (pos + .5f)) < .07f, "sparse decode");
    }
    cuda_check(cudaGraphExecDestroy(exec));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(s));
    std::printf("PASS %s load8, finite scales, causal prefill, sparse live-position graph replay\n", nc_kv_type_name(fmt));
}
// A recorded step replays the grid it was captured with, so the grid must not grow with
// --ctx. Its blocks walk the live keys: the scores keep the bits of a call that knows the
// position, and nothing past the live key is written.
template<NcKvType fmt> void recorded_scores() {
    check(nc_kv::score_grid(8192, 4, true).x == 2048 && nc_kv::score_grid(262144, 4, true).x == 2048, "recorded grid is bounded");
    check(nc_kv::score_grid(4099, 4, true).x == 1025 && nc_kv::score_grid(262144, 4, false).x == 65536, "other grids cover the keys");
    constexpr int d = 128, h = 4, rows = 3, cap = 16387;
    Buffer<B> raw(cap * d), q(rows * h * d), w(rows * h), keys(cap * nc_kv_row_bytes(d, fmt) / 2);
    Buffer<float> got(rows * cap), want(rows * cap);
    Buffer<int> live(1);
    for (int i = 0; i < cap * d; ++i) raw.p[i] = B(3.f * std::sin(i * .7f + i / 911));
    for (int i = 0; i < rows * h * d; ++i) q.p[i] = B(std::cos(i * .37f));
    for (int i = 0; i < rows * h; ++i) w.p[i] = B(.5f + i % 5);
    nc_kv::append(fmt, raw.p, nullptr, keys.p, nullptr, 0, cap, d, nullptr);
    for (int pos : {2046, 8190, 16383}) {
        cuda_check(cudaDeviceSynchronize());
        *live.p = pos;
        std::memset(got.p, 0xff, rows * cap * sizeof(float));
        nc_kv::score(fmt, q.p, w.p, keys.p, got.p, 0, rows, cap, h, .04f, nullptr, live.p);
        nc_kv::score(fmt, q.p, w.p, keys.p, want.p, pos, rows, pos + rows, h, .04f, nullptr);
        cuda_check(cudaDeviceSynchronize());
        for (int t = 0; t < rows; ++t) {
            const int n = pos + t + 1;
            check(!std::memcmp(got.p + t * cap, want.p + t * (pos + rows), n * sizeof(float)), "recorded scores keep their bits");
            for (int j = n; j < cap; ++j) check(std::isnan(got.p[t * cap + j]), "recorded scores stop at the live key");
        }
    }
    std::printf("PASS %s recorded scores\n", nc_kv_type_name(fmt));
}
} // namespace
int main() {
    int n = 0;
    const cudaError_t rc = cudaGetDeviceCount(&n);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver || (rc == cudaSuccess && !n)) return 77;
    cuda_check(rc);
    native();
    extended();
    packed<NcKvType::FP8>();
    packed<NcKvType::Q8_0>();
    packed<NcKvType::Q4_0>();
    recorded_scores<NcKvType::FP8>();
    recorded_scores<NcKvType::Q8_0>();
    recorded_scores<NcKvType::Q4_0>();
}
