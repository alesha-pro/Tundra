// SPDX-License-Identifier: MIT
// engine/src/nemochonk/nc_tp2.cuh - 2-rank CUDA-graph-capturable P2P / mapped-host collectives for FITQ 2.0 TP2.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace strata::nemochonk::tp2 {

constexpr int kStripes = 32;

struct alignas(128) Flag {
    uint32_t ready;
    uint32_t ack;
};

struct Box {
    Flag dec_flag;
    Flag pre_flags[kStripes];
};

struct Local {
    uint32_t dec_seq;
    uint32_t pre_seq[kStripes];
    uint32_t fault;
};

struct Link {
    Local* state = nullptr;
    Box* in = nullptr;
    Box* peer = nullptr;
    uint4* dec_recv = nullptr;
    uint4* dec_send = nullptr;
    uint4* pre_recv = nullptr;
    uint4* pre_send = nullptr;
    int rank = 0;
};

struct WideEpilogue {
    float* streams = nullptr;
    const float* write = nullptr;
    const float* ret = nullptr;
    const __nv_bfloat16* extra = nullptr;
    float max_forget = 0.1f;
    int H = 3072;
    int R = 3;
};

__device__ __forceinline__ void st_release_sys(uint32_t* addr, uint32_t v) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(addr) = v;
    __threadfence_system();
#endif
}

__device__ __forceinline__ bool wait_acquire_sys(uint32_t* addr, uint32_t target) {
    const uint64_t start = clock64();
    for (;;) {
        uint32_t now = 0u;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(now) : "l"(addr) : "memory");
#else
        now = *reinterpret_cast<volatile uint32_t*>(addr);
        __threadfence_system();
#endif
        if (now == target) return true;
        if (clock64() - start > 4000000000ULL) return false;
    }
}

__device__ __forceinline__ float tp2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void k_tp2_probe_store(volatile uint64_t* dst, uint64_t salt) {
    const int i = threadIdx.x;
    if (i < 8) {
        dst[i] = salt ^ static_cast<uint64_t>(i * 0x9E3779B97F4A7C15ULL);
    }
    __threadfence_system();
}

// Verifies bidirectional cudaMemcpyPeer AND direct GPU-to-GPU kernel store integrity between dev_a and dev_b.
// Leaves peer access enabled on success; disables peer access and returns false if transfers do not verify
// (e.g., when BAR1 is not resized and RM falls back to unsupported mailbox P2P).
inline bool probe_p2p_pair(int dev_a, int dev_b) {
    if (dev_a == dev_b) return false;
    int can_ab = 0, can_ba = 0;
    if (cudaDeviceCanAccessPeer(&can_ab, dev_a, dev_b) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&can_ba, dev_b, dev_a) != cudaSuccess ||
        !can_ab || !can_ba) {
        return false;
    }

    cudaSetDevice(dev_a);
    const cudaError_t e0 = cudaDeviceEnablePeerAccess(dev_b, 0);
    cudaSetDevice(dev_b);
    const cudaError_t e1 = cudaDeviceEnablePeerAccess(dev_a, 0);
    const bool en_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                       (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
    cudaGetLastError();
    if (!en_ok) return false;

    uint64_t* d_a = nullptr;
    uint64_t* d_b = nullptr;
    uint64_t h_pat[8], h_chk[8] = {};
    for (int i = 0; i < 8; ++i) h_pat[i] = 0x5A3C96A512345670ULL + static_cast<uint64_t>(i);

    bool ok = false;
    if (cudaSetDevice(dev_a) == cudaSuccess && cudaMalloc(&d_a, sizeof(h_pat)) == cudaSuccess &&
        cudaSetDevice(dev_b) == cudaSuccess && cudaMalloc(&d_b, sizeof(h_pat)) == cudaSuccess) {
        bool copy_ok = false;
        if (cudaSetDevice(dev_a) == cudaSuccess &&
            cudaMemcpy(d_a, h_pat, sizeof(h_pat), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaSetDevice(dev_b) == cudaSuccess &&
            cudaMemset(d_b, 0, sizeof(h_pat)) == cudaSuccess &&
            cudaMemcpyPeer(d_b, dev_b, d_a, dev_a, sizeof(h_pat)) == cudaSuccess &&
            cudaMemcpy(h_chk, d_b, sizeof(h_pat), cudaMemcpyDeviceToHost) == cudaSuccess &&
            std::memcmp(h_chk, h_pat, sizeof(h_pat)) == 0) {
            std::memset(h_chk, 0, sizeof(h_chk));
            if (cudaSetDevice(dev_a) == cudaSuccess &&
                cudaMemset(d_a, 0, sizeof(h_pat)) == cudaSuccess &&
                cudaMemcpyPeer(d_a, dev_a, d_b, dev_b, sizeof(h_pat)) == cudaSuccess &&
                cudaMemcpy(h_chk, d_a, sizeof(h_pat), cudaMemcpyDeviceToHost) == cudaSuccess &&
                std::memcmp(h_chk, h_pat, sizeof(h_pat)) == 0) {
                copy_ok = true;
            }
        }

        bool direct_ok = false;
        if (copy_ok) {
            const uint64_t salt_ab = 0xC0FFEE42A1B2C3D4ULL;
            const uint64_t salt_ba = 0xBEEF133798765432ULL;
            bool ab_ok = false, ba_ok = false;
            if (cudaSetDevice(dev_b) == cudaSuccess && cudaMemset(d_b, 0, sizeof(h_pat)) == cudaSuccess &&
                cudaDeviceSynchronize() == cudaSuccess &&
                cudaSetDevice(dev_a) == cudaSuccess) {
                k_tp2_probe_store<<<1, 32>>>(d_b, salt_ab);
                if (cudaDeviceSynchronize() == cudaSuccess &&
                    cudaSetDevice(dev_b) == cudaSuccess &&
                    cudaMemcpy(h_chk, d_b, sizeof(h_pat), cudaMemcpyDeviceToHost) == cudaSuccess) {
                    ab_ok = true;
                    for (int i = 0; i < 8; ++i) {
                        if (h_chk[i] != (salt_ab ^ static_cast<uint64_t>(i * 0x9E3779B97F4A7C15ULL))) ab_ok = false;
                    }
                }
            }
            if (ab_ok &&
                cudaSetDevice(dev_a) == cudaSuccess && cudaMemset(d_a, 0, sizeof(h_pat)) == cudaSuccess &&
                cudaDeviceSynchronize() == cudaSuccess &&
                cudaSetDevice(dev_b) == cudaSuccess) {
                k_tp2_probe_store<<<1, 32>>>(d_a, salt_ba);
                if (cudaDeviceSynchronize() == cudaSuccess &&
                    cudaSetDevice(dev_a) == cudaSuccess &&
                    cudaMemcpy(h_chk, d_a, sizeof(h_pat), cudaMemcpyDeviceToHost) == cudaSuccess) {
                    ba_ok = true;
                    for (int i = 0; i < 8; ++i) {
                        if (h_chk[i] != (salt_ba ^ static_cast<uint64_t>(i * 0x9E3779B97F4A7C15ULL))) ba_ok = false;
                    }
                }
            }
            direct_ok = (ab_ok && ba_ok);
        }
        ok = copy_ok && direct_ok;
    }

    if (d_a) { cudaSetDevice(dev_a); cudaFree(d_a); }
    if (d_b) { cudaSetDevice(dev_b); cudaFree(d_b); }
    if (!ok) {
        cudaSetDevice(dev_a); cudaDeviceDisablePeerAccess(dev_b);
        cudaSetDevice(dev_b); cudaDeviceDisablePeerAccess(dev_a);
        cudaGetLastError();
    }
    return ok;
}

// 2-rank BF16 AllReduce with optional fused wide-residual write (rank-invariant deterministic FP32 sum).
// n_elems must be a multiple of 8 (16 bytes per uint4).
__global__ void k_tp2_allreduce_bf16(
    Link l,
    const __nv_bfloat16* __restrict__ local_in,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_elems,
    WideEpilogue ep)
{
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const bool is_dec = (gridDim.x == 1);
    const int n_vec = n_elems >> 3;  // 8 BF16s per uint4
    const int start = b * blockDim.x + t;
    const int step = gridDim.x * blockDim.x;
    uint4* send_buf = is_dec ? l.dec_send : l.pre_send;
    const uint4* recv_buf = is_dec ? l.dec_recv : l.pre_recv;

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bad;
    __shared__ float s_wf[4];
    __shared__ float s_rf[4];

    if (t == 0) {
        s_epoch = is_dec ? ++l.state->dec_seq : ++l.state->pre_seq[b];
        s_bad = l.state->fault;
    }
    if (ep.streams != nullptr && t < ep.R && t < 4) {
        s_wf[t] = 2.0f * tp2_sigmoid(ep.write[t]);
        s_rf[t] = 1.0f - ep.max_forget + ep.max_forget * tp2_sigmoid(ep.ret[t]);
    }
    __syncthreads();
    if (s_bad) return;

    Flag& self = is_dec ? l.in->dec_flag : l.in->pre_flags[b];
    Flag& remote = is_dec ? l.peer->dec_flag : l.peer->pre_flags[b];
    if (t == 0 && !wait_acquire_sys(&self.ack, s_epoch - 1u)) {
        s_bad = 1u;
        atomicExch(&l.state->fault, 1u);
    }
    __syncthreads();
    if (s_bad) return;

    const uint4* src4 = reinterpret_cast<const uint4*>(local_in);
    for (int i = start; i < n_vec; i += step) {
        send_buf[i] = src4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ready, s_epoch);
        if (!wait_acquire_sys(&self.ready, s_epoch)) {
            s_bad = 1u;
            atomicExch(&l.state->fault, 1u);
        }
    }
    __syncthreads();
    if (s_bad) return;

    uint4* dst4 = out_bf16 ? reinterpret_cast<uint4*>(out_bf16) : nullptr;
    const uint4* extra4 = ep.extra ? reinterpret_cast<const uint4*>(ep.extra) : nullptr;
    for (int i = start; i < n_vec; i += step) {
        const uint4 a_pack = src4[i];
        const uint4 b_pack = recv_buf[i];
        const __nv_bfloat16* a_bf = reinterpret_cast<const __nv_bfloat16*>(&a_pack);
        const __nv_bfloat16* b_bf = reinterpret_cast<const __nv_bfloat16*>(&b_pack);
        uint4 out_pack;
        __nv_bfloat16* o_bf = reinterpret_cast<__nv_bfloat16*>(&out_pack);
        const uint4 ex_pack = extra4 ? extra4[i] : make_uint4(0u, 0u, 0u, 0u);
        const __nv_bfloat16* ex_bf = reinterpret_cast<const __nv_bfloat16*>(&ex_pack);

        const int base = i << 3;
        const int row = (ep.streams != nullptr) ? (base / ep.H) : 0;
        const int col0 = (ep.streams != nullptr) ? (base - row * ep.H) : 0;
        float* st_base = (ep.streams != nullptr)
            ? (ep.streams + static_cast<int64_t>(row) * ep.R * ep.H + col0)
            : nullptr;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float fa = __bfloat162float(a_bf[j]);
            const float fb = __bfloat162float(b_bf[j]);
            const float sum = (l.rank == 0) ? (fa + fb) : (fb + fa);
            const __nv_bfloat16 h = __float2bfloat16(sum);
            o_bf[j] = h;
            if (st_base != nullptr) {
                float u = __bfloat162float(h);
                if (extra4 != nullptr) u += __bfloat162float(ex_bf[j]);
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    if (r < ep.R) {
                        float& dst_s = st_base[static_cast<int64_t>(r) * ep.H + j];
                        dst_s = fmaf(dst_s, s_rf[r], s_wf[r] * u);
                    }
                }
            }
        }
        if (dst4 != nullptr) dst4[i] = out_pack;
    }
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ack, s_epoch);
    }
}

// Fused 2-rank AllReduce for MoE blocks: reduces BOTH mixer_in [T, H] (BF16) and lat_in [T, L] (FP32)
// in a single PCIe round-trip, applying optional fused wide-residual write on mixer_in.
// H must be a multiple of 8 and L must be a multiple of 4.
__global__ void k_tp2_allreduce_fused_hl(
    Link l,
    const __nv_bfloat16* __restrict__ mixer_in,
    const float* __restrict__ lat_in,
    __nv_bfloat16* __restrict__ mixer_out,
    float* __restrict__ lat_out,
    int T, int H, int L,
    WideEpilogue ep)
{
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const bool is_dec = (gridDim.x == 1);
    const int n_mvec = (T * H) >> 3;  // 8 BF16s per uint4
    const int n_lvec = (T * L) >> 2;  // 4 FP32s per uint4
    const int start = b * blockDim.x + t;
    const int step = gridDim.x * blockDim.x;
    uint4* send_buf = is_dec ? l.dec_send : l.pre_send;
    const uint4* recv_buf = is_dec ? l.dec_recv : l.pre_recv;

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bad;
    __shared__ float s_wf[4];
    __shared__ float s_rf[4];

    if (t == 0) {
        s_epoch = is_dec ? ++l.state->dec_seq : ++l.state->pre_seq[b];
        s_bad = l.state->fault;
    }
    if (ep.streams != nullptr && t < ep.R && t < 4) {
        s_wf[t] = 2.0f * tp2_sigmoid(ep.write[t]);
        s_rf[t] = 1.0f - ep.max_forget + ep.max_forget * tp2_sigmoid(ep.ret[t]);
    }
    __syncthreads();
    if (s_bad) return;

    Flag& self = is_dec ? l.in->dec_flag : l.in->pre_flags[b];
    Flag& remote = is_dec ? l.peer->dec_flag : l.peer->pre_flags[b];
    if (t == 0 && !wait_acquire_sys(&self.ack, s_epoch - 1u)) {
        s_bad = 1u;
        atomicExch(&l.state->fault, 1u);
    }
    __syncthreads();
    if (s_bad) return;

    const uint4* m_src4 = reinterpret_cast<const uint4*>(mixer_in);
    const uint4* l_src4 = reinterpret_cast<const uint4*>(lat_in);
    for (int i = start; i < n_mvec; i += step) {
        send_buf[i] = m_src4[i];
    }
    for (int i = start; i < n_lvec; i += step) {
        send_buf[n_mvec + i] = l_src4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ready, s_epoch);
        if (!wait_acquire_sys(&self.ready, s_epoch)) {
            s_bad = 1u;
            atomicExch(&l.state->fault, 1u);
        }
    }
    __syncthreads();
    if (s_bad) return;

    uint4* m_dst4 = mixer_out ? reinterpret_cast<uint4*>(mixer_out) : nullptr;
    for (int i = start; i < n_mvec; i += step) {
        const uint4 a_pack = m_src4[i];
        const uint4 b_pack = recv_buf[i];
        const __nv_bfloat16* a_bf = reinterpret_cast<const __nv_bfloat16*>(&a_pack);
        const __nv_bfloat16* b_bf = reinterpret_cast<const __nv_bfloat16*>(&b_pack);
        uint4 out_pack;
        __nv_bfloat16* o_bf = reinterpret_cast<__nv_bfloat16*>(&out_pack);

        const int base = i << 3;
        const int row = (ep.streams != nullptr) ? (base / H) : 0;
        const int col0 = (ep.streams != nullptr) ? (base - row * H) : 0;
        float* st_base = (ep.streams != nullptr)
            ? (ep.streams + static_cast<int64_t>(row) * ep.R * H + col0)
            : nullptr;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float fa = __bfloat162float(a_bf[j]);
            const float fb = __bfloat162float(b_bf[j]);
            const float sum = (l.rank == 0) ? (fa + fb) : (fb + fa);
            const __nv_bfloat16 h = __float2bfloat16(sum);
            o_bf[j] = h;
            if (st_base != nullptr) {
                const float u = __bfloat162float(h);
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    if (r < ep.R) {
                        float& dst_s = st_base[static_cast<int64_t>(r) * H + j];
                        dst_s = fmaf(dst_s, s_rf[r], s_wf[r] * u);
                    }
                }
            }
        }
        if (m_dst4 != nullptr) m_dst4[i] = out_pack;
    }

    float4* l_dst4 = reinterpret_cast<float4*>(lat_out);
    for (int i = start; i < n_lvec; i += step) {
        const uint4 ap = l_src4[i];
        const uint4 bp = recv_buf[n_mvec + i];
        const float4 fa = *reinterpret_cast<const float4*>(&ap);
        const float4 fb = *reinterpret_cast<const float4*>(&bp);
        float4 s;
        if (l.rank == 0) {
            s.x = fa.x + fb.x; s.y = fa.y + fb.y; s.z = fa.z + fb.z; s.w = fa.w + fb.w;
        } else {
            s.x = fb.x + fa.x; s.y = fb.y + fa.y; s.z = fb.z + fa.z; s.w = fb.w + fa.w;
        }
        l_dst4[i] = s;
    }
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ack, s_epoch);
    }
}

// 2-rank FP32 AllReduce (used for non-shortcut MTP MoE latent reduction).
// n_elems must be a multiple of 4 (16 bytes per float4).
__global__ void k_tp2_allreduce_f32(
    Link l,
    const float* __restrict__ local_in,
    float* __restrict__ out_f32,
    int n_elems)
{
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const bool is_dec = (gridDim.x == 1);
    const int n_vec = n_elems >> 2;
    const int start = b * blockDim.x + t;
    const int step = gridDim.x * blockDim.x;
    uint4* send_buf = is_dec ? l.dec_send : l.pre_send;
    const uint4* recv_buf = is_dec ? l.dec_recv : l.pre_recv;

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bad;
    if (t == 0) {
        s_epoch = is_dec ? ++l.state->dec_seq : ++l.state->pre_seq[b];
        s_bad = l.state->fault;
    }
    __syncthreads();
    if (s_bad) return;

    Flag& self = is_dec ? l.in->dec_flag : l.in->pre_flags[b];
    Flag& remote = is_dec ? l.peer->dec_flag : l.peer->pre_flags[b];
    if (t == 0 && !wait_acquire_sys(&self.ack, s_epoch - 1u)) {
        s_bad = 1u;
        atomicExch(&l.state->fault, 1u);
    }
    __syncthreads();
    if (s_bad) return;

    const uint4* src4 = reinterpret_cast<const uint4*>(local_in);
    for (int i = start; i < n_vec; i += step) send_buf[i] = src4[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ready, s_epoch);
        if (!wait_acquire_sys(&self.ready, s_epoch)) {
            s_bad = 1u;
            atomicExch(&l.state->fault, 1u);
        }
    }
    __syncthreads();
    if (s_bad) return;

    float4* dst4 = reinterpret_cast<float4*>(out_f32);
    for (int i = start; i < n_vec; i += step) {
        const uint4 ap = src4[i];
        const uint4 bp = recv_buf[i];
        const float4 fa = *reinterpret_cast<const float4*>(&ap);
        const float4 fb = *reinterpret_cast<const float4*>(&bp);
        float4 s;
        if (l.rank == 0) {
            s.x = fa.x + fb.x; s.y = fa.y + fb.y; s.z = fa.z + fb.z; s.w = fa.w + fb.w;
        } else {
            s.x = fb.x + fa.x; s.y = fb.y + fa.y; s.z = fb.z + fa.z; s.w = fb.w + fa.w;
        }
        dst4[i] = s;
    }
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ack, s_epoch);
    }
}

// 2-rank vocab-sharded argmax merge for n_rows (1..8) rows.
// Exchanges 16 bytes per pair (value + global_id) via stripe 0; tie-breaks deterministically toward smaller ID.
__global__ void k_tp2_argmax_merge(
    Link l,
    const int32_t* __restrict__ local_ids,
    const float* __restrict__ local_vals,
    int n_rows,
    int vocab_offset,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals)
{
    const int t = threadIdx.x;
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_bad;
    if (t == 0) {
        s_epoch = ++l.state->dec_seq;
        s_bad = l.state->fault;
    }
    __syncthreads();
    if (s_bad) return;

    Flag& self = l.in->dec_flag;
    Flag& remote = l.peer->dec_flag;
    if (t == 0 && !wait_acquire_sys(&self.ack, s_epoch - 1u)) {
        s_bad = 1u;
        atomicExch(&l.state->fault, 1u);
    }
    __syncthreads();
    if (s_bad) return;

    if (t < n_rows) {
        const float v = local_vals[t];
        const uint32_t gid = static_cast<uint32_t>(local_ids[t] + vocab_offset);
        l.dec_send[t] = make_uint4(__float_as_uint(v), gid, 0u, 0u);
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ready, s_epoch);
        if (!wait_acquire_sys(&self.ready, s_epoch)) {
            s_bad = 1u;
            atomicExch(&l.state->fault, 1u);
        }
    }
    __syncthreads();
    if (s_bad) return;

    if (t < n_rows) {
        const float va = local_vals[t];
        const int32_t ida = local_ids[t] + vocab_offset;
        const uint4 rp = l.dec_recv[t];
        const float vb = __uint_as_float(rp.x);
        const int32_t idb = static_cast<int32_t>(rp.y);
        const bool b_better = (vb > va) || (vb == va && idb < ida);
        out_ids[t] = b_better ? idb : ida;
        if (out_vals != nullptr) out_vals[t] = b_better ? vb : va;
    }
    __syncthreads();
    if (t == 0) {
        st_release_sys(&remote.ack, s_epoch);
    }
}

struct Fabric {
    Box* inbox[2] = {};
    Local* state[2] = {};
    Link link[2] = {};
    int dev[2] = {-1, -1};
    bool direct = false;

    static size_t align128(size_t n) noexcept {
        return (n + 127u) & ~size_t(127u);
    }

    static constexpr size_t kDecPayloadBytes = 256u * 1024u;  // holds up to T=16 * (H*2 + L*4) with headroom

    bool init(int dev0, int dev1, size_t max_payload_bytes, bool use_direct_p2p) {
        release();
        dev[0] = dev0;
        dev[1] = dev1;
        direct = use_direct_p2p;
        const size_t box_bytes = align128(sizeof(Box));
        const size_t pre_bytes = align128(std::max<size_t>(max_payload_bytes, 4096u));
        const size_t total_bytes = box_bytes + kDecPayloadBytes + pre_bytes;

        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(dev[r]) != cudaSuccess) { release(); return false; }
            if (direct) {
                if (cudaMalloc(&inbox[r], total_bytes) != cudaSuccess ||
                    cudaMemset(inbox[r], 0, box_bytes) != cudaSuccess) {
                    release();
                    return false;
                }
            } else {
                if (cudaHostAlloc(&inbox[r], total_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    release();
                    return false;
                }
                std::memset(inbox[r], 0, box_bytes);
            }
            if (cudaMalloc(&state[r], sizeof(Local)) != cudaSuccess ||
                cudaMemset(state[r], 0, sizeof(Local)) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                release();
                return false;
            }
        }
        for (int r = 0; r < 2; ++r) {
            auto& l = link[r];
            l.rank = r;
            l.state = state[r];
            l.in = inbox[r];
            l.peer = inbox[r ^ 1];
            uint8_t* self_base = reinterpret_cast<uint8_t*>(inbox[r]) + box_bytes;
            uint8_t* peer_base = reinterpret_cast<uint8_t*>(inbox[r ^ 1]) + box_bytes;
            l.dec_recv = reinterpret_cast<uint4*>(self_base);
            l.dec_send = reinterpret_cast<uint4*>(peer_base);
            l.pre_recv = reinterpret_cast<uint4*>(self_base + kDecPayloadBytes);
            l.pre_send = reinterpret_cast<uint4*>(peer_base + kDecPayloadBytes);
        }
        return true;
    }

    void release() noexcept {
        for (int r = 0; r < 2; ++r) {
            if (dev[r] >= 0) (void)cudaSetDevice(dev[r]);
            if (state[r]) { (void)cudaFree(state[r]); state[r] = nullptr; }
            if (inbox[r]) {
                if (direct) (void)cudaFree(inbox[r]);
                else (void)cudaFreeHost(inbox[r]);
                inbox[r] = nullptr;
            }
            link[r] = Link{};
            dev[r] = -1;
        }
        direct = false;
    }

    ~Fabric() { release(); }
};

// Disjoint decode lane (1 stripe, T <= kDecodeMaxT) vs fixed-width prefill lane (kStripes, T > kDecodeMaxT):
// every stripe always owns the exact same indices on every call, eliminating cross-stripe races.
static constexpr int kDecodeMaxT = 16;

inline int choose_stripes(int T) noexcept {
    return (T <= kDecodeMaxT) ? 1 : kStripes;
}

inline void launch_allreduce_bf16(const Link& l, const __nv_bfloat16* local_in, __nv_bfloat16* out_bf16,
                                  int T, int H, const WideEpilogue& ep, cudaStream_t stream) {
    const int n_elems = T * H;
    const int blocks = choose_stripes(T);
    k_tp2_allreduce_bf16<<<blocks, 256, 0, stream>>>(l, local_in, out_bf16, n_elems, ep);
}

inline void launch_allreduce_fused_hl(const Link& l, const __nv_bfloat16* mixer_in, const float* lat_in,
                                      __nv_bfloat16* mixer_out, float* lat_out,
                                      int T, int H, int L, const WideEpilogue& ep, cudaStream_t stream) {
    const int blocks = choose_stripes(T);
    k_tp2_allreduce_fused_hl<<<blocks, 256, 0, stream>>>(l, mixer_in, lat_in, mixer_out, lat_out, T, H, L, ep);
}

inline void launch_allreduce_f32(const Link& l, const float* local_in, float* out_f32,
                                 int T, int D, cudaStream_t stream) {
    const int blocks = choose_stripes(T);
    k_tp2_allreduce_f32<<<blocks, 256, 0, stream>>>(l, local_in, out_f32, T * D);
}

inline void launch_argmax_merge(const Link& l, const int32_t* local_ids, const float* local_vals,
                                int n_rows, int vocab_offset, int32_t* out_ids, float* out_vals,
                                cudaStream_t stream) {
    k_tp2_argmax_merge<<<1, 32, 0, stream>>>(l, local_ids, local_vals, n_rows, vocab_offset, out_ids, out_vals);
}

}  // namespace strata::nemochonk::tp2
