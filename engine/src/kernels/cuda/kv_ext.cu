// SPDX-License-Identifier: MIT
#include "strata/core/kv_ext_runtime.hpp"
#include "strata/core/kv_kvarn.hpp"
#include "strata/core/on_device.hpp"
#include <cuda_fp16.h>

namespace strata::core {
namespace {
__global__ void append_rows(half* ring, long long cap, long long start, const int* steps, const float* k, const float* v) {
    const auto row = (steps ? steps[blockIdx.x*kernels::kStepCount + kernels::kStepPos] :
                              start + blockIdx.x) % cap;
    const int d = threadIdx.x;
    ring[row*512+d] = __float2half(k[size_t(blockIdx.x)*512+d]);
    ring[(row+cap)*512+d] = __float2half(v[size_t(blockIdx.x)*512+d]);
}

}

cudaError_t kv_kvarn_encode_ring_cuda(const uint16_t*, size_t, uint8_t*, uint8_t*, int, int, int, cudaStream_t);

bool kv_ext_append_steps(QsaExtState& s, const float* k, const float* v, const int* steps, int n, void* stream) {
    const OnDevice on(s.device);
    append_rows<<<n,512,0,(cudaStream_t)stream>>>((half*)s.ring, s.ring_cap, 0, steps, k, v);
    return cudaGetLastError()==cudaSuccess;
}

bool kv_ext_append(QsaExtState& s, const float* k, const float* v, int n, void* stream) {
    const OnDevice on(s.device);
    const int64_t first = s.config.is_kvarn_codec() ? s.committed_groups*128 :
        kv_ext_std_attn_boundary(s.committed_tokens-1, s.config.pt_tokens);
    if (n <= 0 || s.end+n > s.capacity || s.end+n-first > s.ring_cap) return false;
    append_rows<<<n,512,0,(cudaStream_t)stream>>>((half*)s.ring, s.ring_cap, s.end, nullptr, k, v);
    if (cudaGetLastError() != cudaSuccess) return false;
    s.end += n;
    s.ring_head = s.end % s.ring_cap;
    return true;
}

bool kv_ext_commit(QsaExtState& s, int64_t end, void* stream) {
    const OnDevice on(s.device);
    if (end < s.committed_tokens || end > s.end) return false;
    const auto& c = s.config;
    if (c.is_kvarn_codec()) {
        const auto groups = kv_ext_kvarn_commit_boundary(end, c.pt_tokens)/128;
        for (auto g = s.committed_groups; g < groups; ++g) {
            auto* src = s.ring + (g*128 % s.ring_cap)*512;
            auto* keys = s.keys + g*2*kvarn_tile_bytes(256,c.k_bits);
            auto* values = s.values + g*2*kvarn_tile_bytes(256,c.v_bits);
            if (kv_kvarn_encode_ring_cuda(src,s.ring_cap,keys,values,c.k_bits,c.v_bits,
                                           c.sinkhorn_iters,(cudaStream_t)stream) != cudaSuccess) return false;
        }
        s.committed_groups = groups;
    }
    s.committed_tokens = end;
    return true;
}
}
