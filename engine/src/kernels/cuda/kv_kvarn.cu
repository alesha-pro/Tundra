// SPDX-License-Identifier: MIT
#include "kv_ext_fwht.cuh"
#include <cuda_fp16.h>
#include <mutex>
#include <unordered_set>

namespace strata::core {
namespace {
using namespace kvarn_detail;
constexpr int stride = N + 1;
constexpr int scratch_bytes = (N * stride + 2 * N) * sizeof(float);

__global__ void encode_slice(const float* input, uint8_t* dst, int dim, int bits, int iters,
                             const half* ring, size_t cap, uint8_t* values, int vb) {
    extern __shared__ float x[];
    float* rows = x + N * stride;
    float* cols = rows + N;
    const int t = threadIdx.x;
    float* row = x + t * stride;
    if (blockIdx.y) {
        dst = values;
        bits = vb;
        ring += cap * 512;
    }
    dst += blockIdx.x * kvarn_slice_bytes(bits);
    const int channel = blockIdx.x * N + t;
    for (int i = 0; i < N; ++i)
        x[i*stride+t] = ring ? float(ring[i*512+channel]) : input[i*dim+channel];
    __syncthreads();
    fwht_cuda(row);
    rows[t] = 1;
    __syncthreads();
    for (int j = 0; j < iters; ++j) {
        cols[t] = fit(x+t, stride, rows);
        __syncthreads();
        rows[t] = fit(row, 1, cols);
        __syncthreads();
    }
    cols[t] = store_half(dst, t, cols[t]);
    __syncthreads();
    pack_row(row, cols, t, bits, dst);
}

cudaError_t configure_encoder() {
    static std::mutex mutex;
    static std::unordered_set<int> configured;
    int device;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    std::lock_guard<std::mutex> guard(mutex);
    if (!configured.count(device)) {
        status = cudaFuncSetAttribute(encode_slice, cudaFuncAttributeMaxDynamicSharedMemorySize, scratch_bytes);
        if (status == cudaSuccess) configured.insert(device);
    }
    return status;
}
}  // namespace

cudaError_t kv_kvarn_encode_ring_cuda(const uint16_t* ring, size_t cap, uint8_t* keys, uint8_t* values,
                                     int kb, int vb, int iters, cudaStream_t stream) {
    if (iters != 8 && iters != 16) return cudaErrorInvalidValue;
    const auto status = configure_encoder();
    if (status != cudaSuccess) return status;
    // Ring capacity is a multiple of N. Both heads in each plane are contiguous.
    encode_slice<<<dim3(4,2), N, scratch_bytes, stream>>>(nullptr, keys, 512, kb, iters,
                                                        (const half*)ring, cap, values, vb);
    return cudaGetLastError();
}

cudaError_t kv_kvarn_encode_slices_cuda(const float* input, uint8_t* dst, int head_dim,
                                        int bits, int iters, cudaStream_t stream) {
    if (!input || !dst || !kvarn_tile_bytes(head_dim, bits) || (iters != 8 && iters != 16))
        return cudaErrorInvalidValue;
    const auto status = configure_encoder();
    if (status != cudaSuccess) return status;
    encode_slice<<<head_dim / N, N, scratch_bytes, stream>>>(input, dst, head_dim, bits, iters, nullptr, 0, nullptr, 0);
    return cudaGetLastError();
}
}  // namespace strata::core
