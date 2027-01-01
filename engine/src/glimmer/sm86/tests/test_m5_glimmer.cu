// SPDX-License-Identifier: MIT
// Adapted in part from bpx03/QEngine (MIT); see notices/QENGINE-BPX03-MIT.txt.
#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/kernels/attn_mean.cuh"
#include "glimmer/kernels/attn_paged.cuh"
#include "glimmer/kernels/gguf.cuh"
#include "glimmer/kernels/linear.cuh"
#include "glimmer/prefill/fast_prefill.hpp"
#include "glimmer/tp/tp_gathered.hpp"
#include "glimmer/weights/gguf_tile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace t = glimmer::target;
namespace l = glimmer::linear;
namespace tg = glimmer::tp_gathered;

using B = __nv_bfloat16;

void check_cu(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        throw std::runtime_error("CUDA error at line " + std::to_string(line) + ": " +
                                 cudaGetErrorString(rc));
    }
}
#define CU_TEST(x) check_cu((x), __LINE__)

void require_true(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

uint16_t f32_to_fp16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

uint16_t f32_to_bf16_bits(float v) {
    B b = __float2bfloat16(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

float bf16_bits_to_f32(uint16_t bits) {
    B b{};
    std::memcpy(&b, &bits, sizeof(bits));
    return __bfloat162float(b);
}

struct DevBuf {
    void* ptr = nullptr;
    explicit DevBuf(size_t bytes) {
        CU_TEST(cudaMalloc(&ptr, std::max<size_t>(bytes, 16)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <class T>
    T* as() { return static_cast<T*>(ptr); }
};

void fill_raw_superblock(int qtype, uint8_t* dst, std::mt19937& rng) {
    const int blk_bytes = glimmer::gguf::tile_bytes(qtype) / 8;
    for (int i = 0; i < blk_bytes; ++i) {
        dst[i] = static_cast<uint8_t>(rng() & 0xffu);
    }
    const uint16_t d_bits = f32_to_fp16_bits(0.03125f + 0.015625f * float(rng() & 3u));
    const uint16_t dm_bits = f32_to_fp16_bits(0.015625f + 0.0078125f * float(rng() & 3u));
    if (qtype == 8) {
        for (int s = 0; s < 8; ++s) {
            const uint16_t sb = f32_to_fp16_bits(0.02f + 0.005f * float((rng() + s) & 3u));
            std::memcpy(dst + 34 * s, &sb, 2);
        }
    } else if (qtype == 12) {
        std::memcpy(dst, &d_bits, 2);
        std::memcpy(dst + 2, &dm_bits, 2);
    } else if (qtype == 14) {
        for (int i = 0; i < 16; ++i) {
            int8_t sc = static_cast<int8_t>((int(rng() % 31) - 15));
            if (sc == 0) sc = 1;
            std::memcpy(dst + 192 + i, &sc, 1);
        }
        std::memcpy(dst + 208, &d_bits, 2);
    } else if (qtype == 10) {
        std::memcpy(dst + 80, &d_bits, 2);
        std::memcpy(dst + 82, &dm_bits, 2);
    } else if (qtype == 11) {
        std::memcpy(dst + 108, &d_bits, 2);
    } else if (qtype == 18) {
        std::memcpy(dst, &d_bits, 2);
    }
}

struct PackedMatrixGpu {
    glimmer::Layout layout{};
    DevBuf codes;
    DevBuf norm;
    l::Weight weight{};

    PackedMatrixGpu(int qtype, int n, int k, uint32_t seed, glimmer::gguf::Compute& native)
        : layout{n, k, 0, qtype},
          codes(size_t(n / 8) * size_t(k / 256) * size_t(glimmer::gguf::tile_bytes(qtype))),
          norm(size_t(n) * sizeof(float)) {
        const int blocks = k / 256;
        const size_t blk_bytes = size_t(glimmer::gguf::tile_bytes(qtype) / 8);
        const size_t pitch = size_t(blocks) * blk_bytes;
        std::vector<uint8_t> raw(size_t(n) * pitch);
        std::mt19937 rng(seed);
        for (int r = 0; r < n; ++r) {
            for (int b = 0; b < blocks; ++b) {
                fill_raw_superblock(qtype, raw.data() + size_t(r) * pitch + size_t(b) * blk_bytes, rng);
            }
        }
        const size_t packed_bytes = size_t(n / 8) * size_t(blocks) * size_t(glimmer::gguf::tile_bytes(qtype));
        std::vector<uint8_t> tiled(packed_bytes);
        glimmer::gguf::pack_tiles(qtype, raw.data(), pitch, n, blocks, nullptr, tiled.data());
        CU_TEST(cudaMemcpy(codes.ptr, tiled.data(), packed_bytes, cudaMemcpyHostToDevice));
        weight = l::Weight{layout, codes.as<uint8_t>(), nullptr, norm.as<float>()};
        native.measure(weight, norm.as<float>(), nullptr);
        CU_TEST(cudaDeviceSynchronize());
    }
};

double cosine_similarity(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    require_true(a.size() == b.size(), "size mismatch in cosine_similarity");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = bf16_bits_to_f32(a[i]);
        const double vb = bf16_bits_to_f32(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_fast_prefill_kernels() {
    glimmer::gguf::Compute native(nullptr);
    glimmer::prefill::FastPrefill fast(nullptr);
    CU_TEST(cudaDeviceSynchronize());

    constexpr int kScratchBytes = 16 << 20;
    DevBuf scratch_ref(kScratchBytes);
    DevBuf scratch_fast(kScratchBytes);

    // 1. Test linear projection across Q8_0 (8), Q4_K (12), Q6_K (14), and IQ3_XXS (18),
    // including ragged M = 192 (aligned for baseline Compute) and M = 273 (unaligned ragged tail for FastPrefill vs M=16 chunks).
    for (int qtype : {8, 12, 14, 18}) {
        constexpr int M = 192;
        constexpr int K = 1024;
        constexpr int N = 512;
        PackedMatrixGpu mat(qtype, N, K, 1000u + uint32_t(qtype), native);

        std::mt19937 rng(2000u + uint32_t(qtype));
        std::normal_distribution<float> dist(0.0f, 0.75f);
        std::vector<uint16_t> h_x(size_t(M) * K);
        for (auto& v : h_x) v = f32_to_bf16_bits(dist(rng));

        DevBuf d_x(h_x.size() * sizeof(uint16_t));
        DevBuf d_out_ref(size_t(M) * N * sizeof(uint16_t));
        DevBuf d_out_fast(size_t(M) * N * sizeof(uint16_t));
        CU_TEST(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CU_TEST(cudaMemset(d_out_ref.ptr, 0, size_t(M) * N * sizeof(uint16_t)));
        CU_TEST(cudaMemset(d_out_fast.ptr, 0, size_t(M) * N * sizeof(uint16_t)));

        l::Job jr{};
        jr.m = M;
        jr.x = d_x.as<B>();
        jr.count = 1;
        jr.w[0] = mat.weight;
        jr.rounded = d_out_ref.as<B>();
        native.run(jr, scratch_ref.ptr, kScratchBytes, nullptr, nullptr);

        l::Job jf = jr;
        jf.rounded = d_out_fast.as<B>();
        require_true(fast.can_run(jf), "FastPrefill::can_run returned false for valid job");
        fast.run(jf, scratch_fast.ptr, kScratchBytes, nullptr);
        CU_TEST(cudaDeviceSynchronize());

        std::vector<uint16_t> h_ref(size_t(M) * N), h_fast(size_t(M) * N);
        CU_TEST(cudaMemcpy(h_ref.data(), d_out_ref.ptr, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_fast.data(), d_out_fast.ptr, h_fast.size() * 2, cudaMemcpyDeviceToHost));
        const double cos_sim = cosine_similarity(h_ref, h_fast);
        require_true(cos_sim > 0.9999,
                     "FastPrefill cosine similarity too low for qtype=" + std::to_string(qtype) +
                     ": " + std::to_string(cos_sim));

        // Ragged M = 145 (non-multiple of 64) vs 16-row Narrow16 reference chunks.
        constexpr int M_RAG = 145;
        constexpr int M_PAD = 160;
        std::vector<uint16_t> h_x_rag(size_t(M_PAD) * K, 0);
        for (size_t i = 0; i < size_t(M_RAG) * K; ++i) h_x_rag[i] = f32_to_bf16_bits(dist(rng));
        DevBuf d_x_rag(h_x_rag.size() * 2);
        DevBuf d_rag_ref(size_t(M_PAD) * N * 2);
        DevBuf d_rag_fast(size_t(M_RAG) * N * 2);
        CU_TEST(cudaMemcpy(d_x_rag.ptr, h_x_rag.data(), h_x_rag.size() * 2, cudaMemcpyHostToDevice));
        for (int off = 0; off < M_PAD; off += 16) {
            l::Job j16{};
            j16.m = 16;
            j16.x = d_x_rag.as<B>() + size_t(off) * K;
            j16.count = 1;
            j16.w[0] = mat.weight;
            j16.rounded = d_rag_ref.as<B>() + size_t(off) * N;
            native.run(j16, scratch_ref.ptr, kScratchBytes, nullptr, nullptr);
        }
        l::Job jfast_rag{};
        jfast_rag.m = M_RAG;
        jfast_rag.x = d_x_rag.as<B>();
        jfast_rag.count = 1;
        jfast_rag.w[0] = mat.weight;
        jfast_rag.rounded = d_rag_fast.as<B>();
        fast.run(jfast_rag, scratch_fast.ptr, kScratchBytes, nullptr);
        CU_TEST(cudaDeviceSynchronize());

        std::vector<uint16_t> h_rag_ref(size_t(M_RAG) * N), h_rag_fast(size_t(M_RAG) * N);
        CU_TEST(cudaMemcpy(h_rag_ref.data(), d_rag_ref.ptr, h_rag_ref.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_rag_fast.data(), d_rag_fast.ptr, h_rag_fast.size() * 2, cudaMemcpyDeviceToHost));
        const double rag_cos = cosine_similarity(h_rag_ref, h_rag_fast);
        require_true(rag_cos > 0.9999,
                     "FastPrefill ragged cosine similarity too low for qtype=" + std::to_string(qtype) +
                     ": " + std::to_string(rag_cos));
    }

    // 2. Test fused FastPrefill::norm -> heterogeneous-qtype multi-slab fused SwiGLU at K = 6656
    // (Gate = IQ3_XXS symmetric, Up = Q4_K asymmetric 2-term, exercising both Large M64xN32 and Small M32xN16 CTAs).
    for (int N : {512, 1024}) {
        constexpr int M = 256;
        constexpr int K = 6656;
        PackedMatrixGpu gate_w(18, N, K, 4100u + uint32_t(N), native);
        PackedMatrixGpu up_w(12, N, K, 4200u + uint32_t(N), native);

        std::mt19937 rng(4300u);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<uint16_t> h_res(size_t(M) * K), h_branch(size_t(M) * K);
        std::vector<uint16_t> h_post(K), h_pre(K);
        for (auto& v : h_res) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_branch) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_post) v = f32_to_bf16_bits(0.1f * dist(rng));
        for (auto& v : h_pre) v = f32_to_bf16_bits(0.1f * dist(rng));

        DevBuf d_res_ref(h_res.size() * 2), d_res_fast(h_res.size() * 2);
        DevBuf d_branch(h_branch.size() * 2), d_post(h_post.size() * 2), d_pre(h_pre.size() * 2);
        DevBuf d_x_ref(h_res.size() * 2), d_x_fast(h_res.size() * 2);
        DevBuf d_g(size_t(M) * N * 2), d_u(size_t(M) * N * 2);
        DevBuf d_glu_ref(size_t(M) * N * 2), d_glu_fast(size_t(M) * N * 2);

        CU_TEST(cudaMemcpy(d_res_ref.ptr, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_res_fast.ptr, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_branch.ptr, h_branch.data(), h_branch.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_post.ptr, h_post.data(), h_post.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_pre.ptr, h_pre.data(), h_pre.size() * 2, cudaMemcpyHostToDevice));

        for (int off = 0; off < M; off += 16) {
            native.norm(16,
                        d_res_ref.as<B>() + size_t(off) * K,
                        d_branch.as<B>() + size_t(off) * K,
                        d_post.as<B>(), d_pre.as<B>(),
                        d_x_ref.as<B>() + size_t(off) * K,
                        false, scratch_ref.ptr, nullptr);
            native.forget();
        }
        l::Job j_ref{};
        j_ref.m = M;
        j_ref.x = d_x_ref.as<B>();
        j_ref.count = 2;
        j_ref.w[0] = gate_w.weight;
        j_ref.w[1] = up_w.weight;
        j_ref.direct[0] = d_g.as<B>();
        j_ref.direct[1] = d_u.as<B>();
        native.run(j_ref, scratch_ref.ptr, kScratchBytes, nullptr, nullptr);
        t::swiglu(M, N, d_g.as<B>(), d_u.as<B>(), d_glu_ref.as<B>(), t::Quant{}, nullptr);

        fast.norm(M, d_res_fast.as<B>(), d_branch.as<B>(), d_post.as<B>(), d_pre.as<B>(),
                  d_x_fast.as<B>(), false, scratch_fast.ptr, kScratchBytes, nullptr);
        l::Job j_fast{};
        j_fast.m = M;
        j_fast.x = d_x_fast.as<B>();
        j_fast.count = 2;
        j_fast.w[0] = gate_w.weight;
        j_fast.w[1] = up_w.weight;
        j_fast.swiglu = true;
        j_fast.single_silu = true;
        j_fast.rounded = d_glu_fast.as<B>();
        require_true(fast.can_run(j_fast), "FastPrefill::can_run SwiGLU false");
        fast.run(j_fast, scratch_fast.ptr, kScratchBytes, nullptr);
        CU_TEST(cudaDeviceSynchronize());

        // Norm residual & x must be bit-identical to Compute::norm!
        std::vector<uint16_t> h_x_r(size_t(M) * K), h_x_f(size_t(M) * K);
        CU_TEST(cudaMemcpy(h_x_r.data(), d_x_ref.ptr, h_x_r.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_x_f.data(), d_x_fast.ptr, h_x_f.size() * 2, cudaMemcpyDeviceToHost));
        require_true(h_x_r == h_x_f, "FastPrefill::norm BF16 output mismatch vs Compute::norm");

        std::vector<uint16_t> h_glu_r(size_t(M) * N), h_glu_f(size_t(M) * N);
        CU_TEST(cudaMemcpy(h_glu_r.data(), d_glu_ref.ptr, h_glu_r.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_glu_f.data(), d_glu_fast.ptr, h_glu_f.size() * 2, cudaMemcpyDeviceToHost));
        const double glu_cos = cosine_similarity(h_glu_r, h_glu_f);
        require_true(glu_cos > 0.9999, "FastPrefill SwiGLU cosine similarity too low: " + std::to_string(glu_cos));
    }

    // 3. Test wide M > 256 persistent mbarrier path (M = 512, ragged M = 709, and M = 2048)
    // across multi-part heterogeneous QKVG (Q8_0, Q4_K, Q6_K, IQ3_XXS) and heterogeneous Fused SwiGLU.
    {
        constexpr int K = 1024;
        PackedMatrixGpu w_q(18, 256, K, 5101u, native);
        PackedMatrixGpu w_k(8,  128, K, 5102u, native);
        PackedMatrixGpu w_v(14, 128, K, 5103u, native);
        PackedMatrixGpu w_g(12, 256, K, 5104u, native);

        PackedMatrixGpu glu_gate(14, 1024, K, 5201u, native);
        PackedMatrixGpu glu_up(12,   1024, K, 5202u, native);

        for (int M : {512, 709, 2048}) {
            const int M_PAD = ((M + 15) / 16) * 16;
            std::mt19937 rng(5300u + uint32_t(M));
            std::normal_distribution<float> dist(0.0f, 0.6f);
            std::vector<uint16_t> h_x(size_t(M_PAD) * K, 0);
            for (size_t i = 0; i < size_t(M) * K; ++i) h_x[i] = f32_to_bf16_bits(dist(rng));
            DevBuf d_x(h_x.size() * 2);
            CU_TEST(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

            DevBuf rq(size_t(M_PAD) * 256 * 2), rk(size_t(M_PAD) * 128 * 2);
            DevBuf rv(size_t(M_PAD) * 128 * 2), rg(size_t(M_PAD) * 256 * 2);
            DevBuf fq(size_t(M) * 256 * 2), fk(size_t(M) * 128 * 2);
            DevBuf fv(size_t(M) * 128 * 2), fg(size_t(M) * 256 * 2);

            for (int off = 0; off < M_PAD; off += 16) {
                l::Job j16{};
                j16.m = 16;
                j16.x = d_x.as<B>() + size_t(off) * K;
                j16.count = 4;
                j16.w[0] = w_q.weight; j16.w[1] = w_k.weight;
                j16.w[2] = w_v.weight; j16.w[3] = w_g.weight;
                j16.direct[0] = rq.as<B>() + size_t(off) * 256;
                j16.direct[1] = rk.as<B>() + size_t(off) * 128;
                j16.direct[2] = rv.as<B>() + size_t(off) * 128;
                j16.direct[3] = rg.as<B>() + size_t(off) * 256;
                native.run(j16, scratch_ref.ptr, kScratchBytes, nullptr, nullptr);
            }

            l::Job jf{};
            jf.m = M;
            jf.x = d_x.as<B>();
            jf.count = 4;
            jf.w[0] = w_q.weight; jf.w[1] = w_k.weight;
            jf.w[2] = w_v.weight; jf.w[3] = w_g.weight;
            jf.direct[0] = fq.as<B>();
            jf.direct[1] = fk.as<B>();
            jf.direct[2] = fv.as<B>();
            jf.direct[3] = fg.as<B>();
            require_true(fast.can_run(jf), "FastPrefill::can_run false for wide QKVG");
            fast.run(jf, scratch_fast.ptr, kScratchBytes, nullptr);
            CU_TEST(cudaDeviceSynchronize());

            auto check_part = [&](DevBuf& ref_b, DevBuf& fast_b, int cols, const char* tag) {
                std::vector<uint16_t> hr(size_t(M) * cols), hf(size_t(M) * cols);
                CU_TEST(cudaMemcpy(hr.data(), ref_b.ptr, hr.size() * 2, cudaMemcpyDeviceToHost));
                CU_TEST(cudaMemcpy(hf.data(), fast_b.ptr, hf.size() * 2, cudaMemcpyDeviceToHost));
                const double cs = cosine_similarity(hr, hf);
                require_true(cs > 0.9999,
                             std::string("Wide QKVG ") + tag + " M=" + std::to_string(M) +
                             " cosine too low: " + std::to_string(cs));
            };
            check_part(rq, fq, 256, "Q");
            check_part(rk, fk, 128, "K");
            check_part(rv, fv, 128, "V");
            check_part(rg, fg, 256, "G");

            // Wide Fused SwiGLU at M = 512 / 709 / 2048 (multi-wave + Split-K determinism check).
            DevBuf d_rg(size_t(M_PAD) * 1024 * 2), d_ru(size_t(M_PAD) * 1024 * 2);
            DevBuf d_rglu(size_t(M_PAD) * 1024 * 2), d_fglu(size_t(M) * 1024 * 2), d_fglu2(size_t(M) * 1024 * 2);
            for (int off = 0; off < M_PAD; off += 16) {
                l::Job j16{};
                j16.m = 16;
                j16.x = d_x.as<B>() + size_t(off) * K;
                j16.count = 2;
                j16.w[0] = glu_gate.weight;
                j16.w[1] = glu_up.weight;
                j16.direct[0] = d_rg.as<B>() + size_t(off) * 1024;
                j16.direct[1] = d_ru.as<B>() + size_t(off) * 1024;
                native.run(j16, scratch_ref.ptr, kScratchBytes, nullptr, nullptr);
            }
            t::swiglu(M_PAD, 1024, d_rg.as<B>(), d_ru.as<B>(), d_rglu.as<B>(), t::Quant{}, nullptr);

            l::Job jglu{};
            jglu.m = M;
            jglu.x = d_x.as<B>();
            jglu.count = 2;
            jglu.w[0] = glu_gate.weight;
            jglu.w[1] = glu_up.weight;
            jglu.swiglu = true;
            jglu.single_silu = true;
            jglu.rounded = d_fglu.as<B>();
            require_true(fast.can_run(jglu), "FastPrefill::can_run false for wide SwiGLU");
            fast.run(jglu, scratch_fast.ptr, kScratchBytes, nullptr);
            jglu.rounded = d_fglu2.as<B>();
            fast.run(jglu, scratch_fast.ptr, kScratchBytes, nullptr);
            CU_TEST(cudaDeviceSynchronize());
            check_part(d_rglu, d_fglu, 1024, "SwiGLU");

            std::vector<uint16_t> h1(size_t(M) * 1024), h2(size_t(M) * 1024);
            CU_TEST(cudaMemcpy(h1.data(), d_fglu.ptr, h1.size() * 2, cudaMemcpyDeviceToHost));
            CU_TEST(cudaMemcpy(h2.data(), d_fglu2.ptr, h2.size() * 2, cudaMemcpyDeviceToHost));
            require_true(h1 == h2, "FastPrefill wide SwiGLU non-deterministic across runs at M=" + std::to_string(M));
        }

        // Wide W4A8 M128xN128 path (heterogeneous IQ3_XXS + signed-scale Q3_K and asymmetric Q4_K SwiGLU across M = 512, 709, 2048).
        PackedMatrixGpu w4_gate(18, 1024, K, 5401u, native);
        PackedMatrixGpu w4_up_11(11, 1024, K, 5413u, native);
        PackedMatrixGpu w4_up_12(12, 1024, K, 5414u, native);
        for (int up_qtype : {11, 12}) {
            const PackedMatrixGpu& w4_up = (up_qtype == 11) ? w4_up_11 : w4_up_12;
            for (int M : {512, 709, 2048}) {
                const int M_PAD = ((M + 15) / 16) * 16;
                std::mt19937 rng(5500u + uint32_t(M) + uint32_t(up_qtype));
                std::normal_distribution<float> dist(0.0f, 0.6f);
                std::vector<uint16_t> h_x(size_t(M_PAD) * K, 0);
                for (size_t i = 0; i < size_t(M) * K; ++i) h_x[i] = f32_to_bf16_bits(dist(rng));
                DevBuf d_x(h_x.size() * 2);
                CU_TEST(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

                DevBuf d_rg(size_t(M_PAD) * 1024 * 2), d_ru(size_t(M_PAD) * 1024 * 2);
                DevBuf d_rglu(size_t(M_PAD) * 1024 * 2), d_fglu(size_t(M) * 1024 * 2), d_fglu2(size_t(M) * 1024 * 2);
                for (int off = 0; off < M_PAD; off += 16) {
                    l::Job j16{};
                    j16.m = 16;
                    j16.x = d_x.as<B>() + size_t(off) * K;
                    j16.count = 2;
                    j16.w[0] = w4_gate.weight;
                    j16.w[1] = w4_up.weight;
                    j16.direct[0] = d_rg.as<B>() + size_t(off) * 1024;
                    j16.direct[1] = d_ru.as<B>() + size_t(off) * 1024;
                    native.run(j16, scratch_ref.ptr, kScratchBytes, nullptr, nullptr);
                }
                t::swiglu(M_PAD, 1024, d_rg.as<B>(), d_ru.as<B>(), d_rglu.as<B>(), t::Quant{}, nullptr);

                l::Job jw4{};
                jw4.m = M;
                jw4.x = d_x.as<B>();
                jw4.count = 2;
                jw4.w[0] = w4_gate.weight;
                jw4.w[1] = w4_up.weight;
                jw4.swiglu = true;
                jw4.single_silu = true;
                jw4.rounded = d_fglu.as<B>();
                fast.run(jw4, scratch_fast.ptr, kScratchBytes, nullptr);
                jw4.rounded = d_fglu2.as<B>();
                fast.run(jw4, scratch_fast.ptr, kScratchBytes, nullptr);
                CU_TEST(cudaDeviceSynchronize());

                std::vector<uint16_t> hr(size_t(M) * 1024), hf(size_t(M) * 1024), hf2(size_t(M) * 1024);
                CU_TEST(cudaMemcpy(hr.data(), d_rglu.ptr, hr.size() * 2, cudaMemcpyDeviceToHost));
                CU_TEST(cudaMemcpy(hf.data(), d_fglu.ptr, hf.size() * 2, cudaMemcpyDeviceToHost));
                CU_TEST(cudaMemcpy(hf2.data(), d_fglu2.ptr, hf2.size() * 2, cudaMemcpyDeviceToHost));
                const double cs = cosine_similarity(hr, hf);
                const double min_cs = (up_qtype == 11) ? 0.988 : 0.990;
                require_true(cs > min_cs,
                             "Wide W4A8 SwiGLU up_qtype=" + std::to_string(up_qtype) + " M=" + std::to_string(M) +
                             " cosine too low: " + std::to_string(cs));
                require_true(hf == hf2, "Wide W4A8 SwiGLU non-deterministic at M=" + std::to_string(M));

                // Single linear W4A8 + lossless Q8_0 4+4-bit sum_pair multi-part projection check (total_width >= 2048).
                l::Job jw4_lin{};
                jw4_lin.m = M;
                jw4_lin.x = d_x.as<B>();
                jw4_lin.count = 1;
                jw4_lin.w[0] = w4_gate.weight;
                jw4_lin.rounded = d_fglu.as<B>();
                fast.run(jw4_lin, scratch_fast.ptr, kScratchBytes, nullptr);
                CU_TEST(cudaDeviceSynchronize());
                std::vector<uint16_t> hr_lin(size_t(M) * 1024), hf_lin(size_t(M) * 1024);
                CU_TEST(cudaMemcpy(hr_lin.data(), d_rg.ptr, hr_lin.size() * 2, cudaMemcpyDeviceToHost));
                CU_TEST(cudaMemcpy(hf_lin.data(), d_fglu.ptr, hf_lin.size() * 2, cudaMemcpyDeviceToHost));
                const double cs_lin = cosine_similarity(hr_lin, hf_lin);
                require_true(cs_lin > 0.991,
                             "Wide W4A8 linear M=" + std::to_string(M) + " cosine too low: " + std::to_string(cs_lin));

                if (up_qtype == 11 && M == 512) {
                    DevBuf fk_sum(size_t(M) * 128 * 2), frk_sum(size_t(M_PAD) * 128 * 2);
                    for (int off = 0; off < M_PAD; off += 16) {
                        l::Job j16{};
                        j16.m = 16;
                        j16.x = d_x.as<B>() + size_t(off) * K;
                        j16.count = 1;
                        j16.w[0] = w_k.weight;
                        j16.direct[0] = frk_sum.as<B>() + size_t(off) * 128;
                        native.run(j16, scratch_ref.ptr, kScratchBytes, nullptr, nullptr);
                    }
                    l::Job jmix{};
                    jmix.m = M;
                    jmix.x = d_x.as<B>();
                    jmix.count = 3;
                    jmix.w[0] = w4_gate.weight;
                    jmix.w[1] = w_k.weight; // Q8_0 (128 rows) routed via lossless 4+4-bit sum_pair
                    jmix.w[2] = w4_up.weight;
                    jmix.direct[0] = d_fglu.as<B>();
                    jmix.direct[1] = fk_sum.as<B>();
                    jmix.direct[2] = d_fglu2.as<B>();
                    fast.run(jmix, scratch_fast.ptr, kScratchBytes, nullptr);
                    CU_TEST(cudaDeviceSynchronize());
                    std::vector<uint16_t> hr_k(size_t(M) * 128), hf_k(size_t(M) * 128);
                    CU_TEST(cudaMemcpy(hr_k.data(), frk_sum.ptr, hr_k.size() * 2, cudaMemcpyDeviceToHost));
                    CU_TEST(cudaMemcpy(hf_k.data(), fk_sum.ptr, hf_k.size() * 2, cudaMemcpyDeviceToHost));
                    const double cs_k = cosine_similarity(hr_k, hf_k);
                    require_true(cs_k > 0.9999,
                                 "Wide W4A8+Q8_0 sum_pair K cosine too low: " + std::to_string(cs_k));
                }
            }
        }
    }

    // 4. Test M = 512 PerRowScale + L2-hot down_fuse (fast.norm write_out=false -> gate_up -> down)
    // and sub-chunked FastPrefill::gather_slice (write_out=false -> o_proj) under sanitizer coverage.
    {
        constexpr int M = 512;
        constexpr int K = 6656;
        constexpr int N = 1024;
        constexpr int kBigScratch = 32 << 20;
        DevBuf big_scratch_ref(kBigScratch), big_scratch_fast(kBigScratch);
        PackedMatrixGpu gate_w(18, N, K, 6101u, native);
        PackedMatrixGpu up_w(12, N, K, 6102u, native);
        PackedMatrixGpu down_w(18, K, N, 6103u, native);

        std::mt19937 rng(6200u);
        std::normal_distribution<float> dist(0.0f, 0.4f);
        std::vector<uint16_t> h_res(size_t(M) * K), h_branch(size_t(M) * K);
        std::vector<uint16_t> h_post(K), h_pre(K);
        for (auto& v : h_res) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_branch) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_post) v = f32_to_bf16_bits(0.1f * dist(rng));
        for (auto& v : h_pre) v = f32_to_bf16_bits(0.1f * dist(rng));

        DevBuf d_res_r(h_res.size() * 2), d_res_f(h_res.size() * 2);
        DevBuf d_branch(h_branch.size() * 2), d_post(h_post.size() * 2), d_pre(h_pre.size() * 2);
        DevBuf d_xr(h_res.size() * 2), d_xf(h_res.size() * 2);
        DevBuf d_gr(size_t(M) * N * 2), d_ur(size_t(M) * N * 2);
        DevBuf d_glur(size_t(M) * N * 2), d_gluf(size_t(M) * N * 2);
        DevBuf d_down_r(size_t(M) * K * 2), d_down_f(size_t(M) * K * 2), d_down_f_unfused(size_t(M) * K * 2);

        CU_TEST(cudaMemcpy(d_res_r.ptr, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_res_f.ptr, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_branch.ptr, h_branch.data(), h_branch.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_post.ptr, h_post.data(), h_post.size() * 2, cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_pre.ptr, h_pre.data(), h_pre.size() * 2, cudaMemcpyHostToDevice));

        for (int off = 0; off < M; off += 16) {
            native.norm(16, d_res_r.as<B>() + size_t(off) * K, d_branch.as<B>() + size_t(off) * K,
                        d_post.as<B>(), d_pre.as<B>(), d_xr.as<B>() + size_t(off) * K,
                        false, big_scratch_ref.ptr, nullptr);
            native.forget();
        }
        for (int off = 0; off < M; off += 16) {
            l::Job j16{};
            j16.m = 16;
            j16.x = d_xr.as<B>() + size_t(off) * K;
            j16.count = 2;
            j16.w[0] = gate_w.weight;
            j16.w[1] = up_w.weight;
            j16.direct[0] = d_gr.as<B>() + size_t(off) * N;
            j16.direct[1] = d_ur.as<B>() + size_t(off) * N;
            native.run(j16, big_scratch_ref.ptr, kBigScratch, nullptr, nullptr);
        }
        t::swiglu(M, N, d_gr.as<B>(), d_ur.as<B>(), d_glur.as<B>(), t::Quant{}, nullptr);
        for (int off = 0; off < M; off += 16) {
            l::Job j16{};
            j16.m = 16;
            j16.x = d_glur.as<B>() + size_t(off) * N;
            j16.count = 1;
            j16.w[0] = down_w.weight;
            j16.rounded = d_down_r.as<B>() + size_t(off) * K;
            native.run(j16, big_scratch_ref.ptr, kBigScratch, nullptr, nullptr);
        }

        fast.norm(M, d_res_f.as<B>(), d_branch.as<B>(), d_post.as<B>(), d_pre.as<B>(),
                  d_xf.as<B>(), false, big_scratch_fast.ptr, kBigScratch, nullptr, /*write_out=*/false);
        l::Job j_gu{};
        j_gu.m = M;
        j_gu.x = d_xf.as<B>();
        j_gu.count = 2;
        j_gu.w[0] = gate_w.weight;
        j_gu.w[1] = up_w.weight;
        j_gu.swiglu = true;
        j_gu.single_silu = true;
        j_gu.rounded = d_gluf.as<B>();
        fast.run(j_gu, big_scratch_fast.ptr, kBigScratch, nullptr);

        l::Job j_dn{};
        j_dn.m = M;
        j_dn.x = d_gluf.as<B>();
        j_dn.count = 1;
        j_dn.w[0] = down_w.weight;
        j_dn.rounded = d_down_f.as<B>();
        fast.run(j_dn, big_scratch_fast.ptr, kBigScratch, nullptr);

        // Unfused reference on identical SwiGLU output must match down_fuse bit-for-bit (0 ULP)!
        fast.forget();
        l::Job j_dn_unfused = j_dn;
        j_dn_unfused.rounded = d_down_f_unfused.as<B>();
        fast.run(j_dn_unfused, big_scratch_fast.ptr, kBigScratch, nullptr);
        CU_TEST(cudaDeviceSynchronize());

        std::vector<uint16_t> h_res_ref(size_t(M) * K), h_res_fast(size_t(M) * K);
        CU_TEST(cudaMemcpy(h_res_ref.data(), d_res_r.ptr, h_res_ref.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_res_fast.data(), d_res_f.ptr, h_res_fast.size() * 2, cudaMemcpyDeviceToHost));
        require_true(h_res_ref == h_res_fast, "PerRowScale FastPrefill::norm residual mismatch");

        std::vector<uint16_t> h_glu_r(size_t(M) * N), h_glu_f(size_t(M) * N);
        CU_TEST(cudaMemcpy(h_glu_r.data(), d_glur.ptr, h_glu_r.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_glu_f.data(), d_gluf.ptr, h_glu_f.size() * 2, cudaMemcpyDeviceToHost));
        const double cs_glu = cosine_similarity(h_glu_r, h_glu_f);
        require_true(cs_glu > 0.990, "PerRowScale SwiGLU cosine too low: " + std::to_string(cs_glu));

        std::vector<uint16_t> h_dn_r(size_t(M) * K), h_dn_f(size_t(M) * K), h_dn_u(size_t(M) * K);
        CU_TEST(cudaMemcpy(h_dn_r.data(), d_down_r.ptr, h_dn_r.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_dn_f.data(), d_down_f.ptr, h_dn_f.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_dn_u.data(), d_down_f_unfused.ptr, h_dn_u.size() * 2, cudaMemcpyDeviceToHost));
        require_true(h_dn_f == h_dn_u, "L2-hot down_fuse epilogue mismatch vs unfused down quantization");
        const double cs_dn = cosine_similarity(h_dn_r, h_dn_f);
        require_true(cs_dn > 0.980, "PerRowScale + down_fuse 2-layer IQ3_XXS MLP cosine too low: " + std::to_string(cs_dn));

        // Sub-chunked gather_slice (256 + 256 rows, write_out=false) -> PerRowScale o_proj (4096 -> 1024).
        constexpr int H = 32;
        constexpr int KA = H * 128;
        PackedMatrixGpu o_w(18, 1024, KA, 6301u, native);
        std::vector<t::Mean> h_means(size_t(M) * H);
        std::vector<uint16_t> h_gate(size_t(M) * KA);
        for (auto& rec : h_means) {
            for (int d = 0; d < 128; ++d) rec.y[d] = f32_to_fp16_bits(dist(rng));
            rec.mass = 1.0f;
            rec.pad[0] = rec.pad[1] = rec.pad[2] = 0;
        }
        for (auto& v : h_gate) v = f32_to_bf16_bits(dist(rng));
        DevBuf d_m0(size_t(256) * H * sizeof(t::Mean)), d_m1(size_t(256) * H * sizeof(t::Mean));
        DevBuf d_gate(h_gate.size() * 2), d_ax_r(size_t(M) * KA * 2), d_ax_f(size_t(M) * KA * 2);
        DevBuf d_or(size_t(M) * 1024 * 2), d_of(size_t(M) * 1024 * 2);
        CU_TEST(cudaMemcpy(d_m0.ptr, h_means.data(), size_t(256) * H * sizeof(t::Mean), cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_m1.ptr, h_means.data() + size_t(256) * H, size_t(256) * H * sizeof(t::Mean), cudaMemcpyHostToDevice));
        CU_TEST(cudaMemcpy(d_gate.ptr, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));

        t::Means means0{d_m0.as<t::Mean>(), H, 1, 1, true}, means1{d_m1.as<t::Mean>(), H, 1, 1, true};
        fast.gather_slice(M, 0, 256, means0, d_gate.as<B>(), d_ax_r.as<B>(),
                          /*write_out=*/true, big_scratch_ref.ptr, kBigScratch, nullptr);
        fast.gather_slice(M, 256, 256, means1, d_gate.as<B>() + size_t(256) * KA, d_ax_r.as<B>() + size_t(256) * KA,
                          /*write_out=*/true, big_scratch_ref.ptr, kBigScratch, nullptr);
        fast.forget();
        for (int off = 0; off < M; off += 16) {
            l::Job j16{};
            j16.m = 16;
            j16.x = d_ax_r.as<B>() + size_t(off) * KA;
            j16.count = 1;
            j16.w[0] = o_w.weight;
            j16.rounded = d_or.as<B>() + size_t(off) * 1024;
            native.run(j16, big_scratch_ref.ptr, kBigScratch, nullptr, nullptr);
        }

        fast.gather_slice(M, 0, 256, means0, d_gate.as<B>(), d_ax_f.as<B>(),
                          /*write_out=*/false, big_scratch_fast.ptr, kBigScratch, nullptr);
        fast.gather_slice(M, 256, 256, means1, d_gate.as<B>() + size_t(256) * KA, d_ax_f.as<B>() + size_t(256) * KA,
                          /*write_out=*/false, big_scratch_fast.ptr, kBigScratch, nullptr);
        l::Job j_o{};
        j_o.m = M;
        j_o.x = d_ax_f.as<B>();
        j_o.count = 1;
        j_o.w[0] = o_w.weight;
        j_o.rounded = d_of.as<B>();
        fast.run(j_o, big_scratch_fast.ptr, kBigScratch, nullptr);
        CU_TEST(cudaDeviceSynchronize());

        DevBuf d_m_all(size_t(M) * H * sizeof(t::Mean));
        DevBuf d_of_full(size_t(M) * 1024 * 2);
        CU_TEST(cudaMemcpy(d_m_all.ptr, h_means.data(), size_t(M) * H * sizeof(t::Mean), cudaMemcpyHostToDevice));
        t::Means means_all{d_m_all.as<t::Mean>(), H, 1, 1, true};
        fast.gather(M, means_all, d_gate.as<B>(), d_ax_r.as<B>(), big_scratch_fast.ptr, kBigScratch, nullptr, /*write_out=*/true);
        l::Job j_o_full = j_o;
        j_o_full.x = d_ax_r.as<B>();
        j_o_full.rounded = d_of_full.as<B>();
        fast.run(j_o_full, big_scratch_fast.ptr, kBigScratch, nullptr);
        CU_TEST(cudaDeviceSynchronize());

        std::vector<uint16_t> h_or(size_t(M) * 1024), h_of(size_t(M) * 1024), h_of_full(size_t(M) * 1024);
        CU_TEST(cudaMemcpy(h_or.data(), d_or.ptr, h_or.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_of.data(), d_of.ptr, h_of.size() * 2, cudaMemcpyDeviceToHost));
        CU_TEST(cudaMemcpy(h_of_full.data(), d_of_full.ptr, h_of_full.size() * 2, cudaMemcpyDeviceToHost));
        require_true(h_of == h_of_full, "Sub-chunked gather_slice(write_out=false) mismatch vs full gather(write_out=true)");
        const double cs_o = cosine_similarity(h_or, h_of);
        require_true(cs_o > 0.991, "PerRowScale gather_slice -> o_proj cosine too low: " + std::to_string(cs_o));

        // P1.1 regression: set_w4_cache_budget(0) evicts cached W4 buffers, keeps w4_cache_used_bytes() == 0,
        // and produces bit-identical GEMM output via streaming panel workspace.
        fast.set_w4_cache_budget(0);
        require_true(fast.w4_cache_used_bytes() == 0, "set_w4_cache_budget(0) must clear w4_cache_");
        DevBuf d_of_nobudget(size_t(M) * 1024 * 2);
        fast.gather(M, means_all, d_gate.as<B>(), d_ax_r.as<B>(), big_scratch_fast.ptr, kBigScratch, nullptr, /*write_out=*/true);
        l::Job j_o_nb = j_o_full;
        j_o_nb.rounded = d_of_nobudget.as<B>();
        fast.run(j_o_nb, big_scratch_fast.ptr, kBigScratch, nullptr);
        CU_TEST(cudaDeviceSynchronize());
        require_true(fast.w4_cache_used_bytes() == 0, "w4_cache_ grew past zero budget");
        std::vector<uint16_t> h_of_nb(size_t(M) * 1024);
        CU_TEST(cudaMemcpy(h_of_nb.data(), d_of_nobudget.ptr, h_of_nb.size() * 2, cudaMemcpyDeviceToHost));
        require_true(h_of_nb == h_of_full, "zero-budget panel streaming GEMM output mismatch vs cached W4");
    }
}

void test_paged_attention_bit_exact_isolation() {
    constexpr int max_slots = 4;
    constexpr int max_pos = 2300; // crosses both 512-token page boundaries and 2048 SWA window!
    constexpr int max_pages_per_slot = (max_pos + t::kPageTokens - 1) / t::kPageTokens + 1;
    constexpr int total_pages = max_slots * max_pages_per_slot;
    constexpr int heads = 32;
    constexpr int groups = 2;

    for (bool packed_global : {false, true}) {
        const size_t g_blk_bytes = packed_global ? sizeof(t::KVPacked) : sizeof(t::KVBlock);
        DevBuf d_global_pool(size_t(total_pages) * t::kGlobalLayers * t::kBlocksPerPage * groups * g_blk_bytes);
        DevBuf d_local_pool(size_t(max_slots) * t::kLocalLayers * (t::ring8 / 32) * groups * sizeof(t::KVBlock));
        DevBuf d_page_tables(size_t(max_slots) * max_pages_per_slot * sizeof(int32_t));
        CU_TEST(cudaMemset(d_global_pool.ptr, 0, size_t(total_pages) * t::kGlobalLayers * t::kBlocksPerPage * groups * g_blk_bytes));
        CU_TEST(cudaMemset(d_local_pool.ptr, 0, size_t(max_slots) * t::kLocalLayers * (t::ring8 / 32) * groups * sizeof(t::KVBlock)));

        // Assign intentionally non-linear shuffled physical page IDs so paging indirection is tested thoroughly.
        std::vector<int32_t> h_pt(size_t(max_slots) * max_pages_per_slot, 0);
        std::vector<int32_t> perm(total_pages);
        for (int i = 0; i < total_pages; ++i) perm[size_t(i)] = (i * 7 + 3) % total_pages;
        for (int s = 0; s < max_slots; ++s) {
            for (int p = 0; p < max_pages_per_slot; ++p) {
                h_pt[size_t(s) * max_pages_per_slot + p] = perm[size_t(s * max_pages_per_slot + p)];
            }
        }
        CU_TEST(cudaMemcpy(d_page_tables.ptr, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        t::PagedKvView kv{};
        kv.global_pool = d_global_pool.ptr;
        kv.local_pool = d_local_pool.ptr;
        kv.page_tables = d_page_tables.as<int32_t>();
        kv.total_pages = total_pages;
        kv.max_slots = max_slots;
        kv.max_pages_per_slot = max_pages_per_slot;
        kv.groups = groups;
        kv.packed_global = packed_global;

        const int slot_len[max_slots] = {73, 513, 1340, 2180}; // heterogeneous lengths crossing SWA 2048 & seg_tiles!
        std::mt19937 rng(packed_global ? 9001u : 8001u);
        std::normal_distribution<float> dist(0.0f, 0.6f);

        constexpr int max_batch = 64;
        constexpr size_t max_means = size_t(max_batch) * heads * t::kPagedMaxSegs;
        DevBuf d_q(size_t(max_batch) * 4096 * 2);
        DevBuf d_k(size_t(max_batch) * 256 * 2);
        DevBuf d_v(size_t(max_batch) * 256 * 2);
        DevBuf d_gate(size_t(max_batch) * 4096 * 2);
        DevBuf d_out(size_t(max_batch) * 4096 * 2);
        DevBuf d_slots(size_t(max_batch) * sizeof(int));
        DevBuf d_pos(size_t(max_batch) * sizeof(int));
        DevBuf d_means(max_means * sizeof(t::Mean));

        // Test both local SWA layer (layer = 0) and global NoPE layer (layer = 3).
        for (int layer : {0, 3}) {
            const bool is_global = (layer % 4 == 3);

            // Generate per-slot ground-truth Q/K/V/Gate trajectories and prefill up to slot_len[s] - 1.
            std::vector<std::vector<uint16_t>> last_q(max_slots), last_k(max_slots), last_v(max_slots), last_g(max_slots);
            std::vector<std::vector<uint16_t>> prefill_last_out(max_slots);

            for (int s = 0; s < max_slots; ++s) {
                const int L = slot_len[s];
                std::vector<uint16_t> sq(size_t(L) * 4096), sk(size_t(L) * 256), sv(size_t(L) * 256), sg(size_t(L) * 4096);
                for (auto& x : sq) x = f32_to_bf16_bits(dist(rng));
                for (auto& x : sk) x = f32_to_bf16_bits(dist(rng));
                for (auto& x : sv) x = f32_to_bf16_bits(dist(rng));
                for (auto& x : sg) x = f32_to_bf16_bits(dist(rng));

                last_q[size_t(s)].assign(sq.end() - 4096, sq.end());
                last_k[size_t(s)].assign(sk.end() - 256, sk.end());
                last_v[size_t(s)].assign(sv.end() - 256, sv.end());
                last_g[size_t(s)].assign(sg.end() - 4096, sg.end());

                // Chunked prefill in 64-token chunks (including the final position L-1).
                for (int base = 0; base < L; base += max_batch) {
                    const int m = std::min(max_batch, L - base);
                    std::vector<int> hs(static_cast<size_t>(m), s), hp(static_cast<size_t>(m));
                    for (int r = 0; r < m; ++r) hp[size_t(r)] = base + r;
                    CU_TEST(cudaMemcpy(d_slots.ptr, hs.data(), size_t(m) * sizeof(int), cudaMemcpyHostToDevice));
                    CU_TEST(cudaMemcpy(d_pos.ptr, hp.data(), size_t(m) * sizeof(int), cudaMemcpyHostToDevice));
                    CU_TEST(cudaMemcpy(d_q.ptr, sq.data() + size_t(base) * 4096, size_t(m) * 4096 * 2, cudaMemcpyHostToDevice));
                    CU_TEST(cudaMemcpy(d_k.ptr, sk.data() + size_t(base) * 256, size_t(m) * 256 * 2, cudaMemcpyHostToDevice));
                    CU_TEST(cudaMemcpy(d_v.ptr, sv.data() + size_t(base) * 256, size_t(m) * 256 * 2, cudaMemcpyHostToDevice));
                    CU_TEST(cudaMemcpy(d_gate.ptr, sg.data() + size_t(base) * 4096, size_t(m) * 4096 * 2, cudaMemcpyHostToDevice));
                    const auto sub = t::build_paged_subruns(is_global, m, hs.data(), hp.data());
                    t::paged_attention8(kv, layer, heads, m, d_slots.as<int>(), d_pos.as<int>(), sub,
                                        d_q.as<B>(), d_k.as<B>(), d_v.as<B>(), d_gate.as<B>(), d_out.as<B>(),
                                        d_means.as<t::Mean>(), max_means, nullptr);
                    if (base + m == L) {
                        prefill_last_out[size_t(s)].resize(4096);
                        CU_TEST(cudaMemcpy(prefill_last_out[size_t(s)].data(),
                                           d_out.as<uint16_t>() + size_t(m - 1) * 4096,
                                           4096 * 2, cudaMemcpyDeviceToHost));
                    }
                }
            }

            // Re-evaluate final token L-1 of each slot individually at M = 1: must be 0-ULP bit-identical to prefill!
            std::vector<std::vector<uint16_t>> single_out(max_slots);
            for (int s = 0; s < max_slots; ++s) {
                const int hs[1] = {s};
                const int hp[1] = {slot_len[s] - 1};
                CU_TEST(cudaMemcpy(d_slots.ptr, hs, sizeof(int), cudaMemcpyHostToDevice));
                CU_TEST(cudaMemcpy(d_pos.ptr, hp, sizeof(int), cudaMemcpyHostToDevice));
                CU_TEST(cudaMemcpy(d_q.ptr, last_q[size_t(s)].data(), 4096 * 2, cudaMemcpyHostToDevice));
                CU_TEST(cudaMemcpy(d_k.ptr, last_k[size_t(s)].data(), 256 * 2, cudaMemcpyHostToDevice));
                CU_TEST(cudaMemcpy(d_v.ptr, last_v[size_t(s)].data(), 256 * 2, cudaMemcpyHostToDevice));
                CU_TEST(cudaMemcpy(d_gate.ptr, last_g[size_t(s)].data(), 4096 * 2, cudaMemcpyHostToDevice));
                const auto sub = t::build_paged_subruns(is_global, 1, hs, hp);
                t::paged_attention8(kv, layer, heads, 1, d_slots.as<int>(), d_pos.as<int>(), sub,
                                    d_q.as<B>(), d_k.as<B>(), d_v.as<B>(), d_gate.as<B>(), d_out.as<B>(),
                                    d_means.as<t::Mean>(), max_means, nullptr);
                single_out[size_t(s)].resize(4096);
                CU_TEST(cudaMemcpy(single_out[size_t(s)].data(), d_out.ptr, 4096 * 2, cudaMemcpyDeviceToHost));
                require_true(single_out[size_t(s)] == prefill_last_out[size_t(s)],
                             "0-ULP mismatch between M=64 prefill and M=1 decode on slot " + std::to_string(s) +
                             " layer " + std::to_string(layer));
            }

            // Re-evaluate all 4 slots simultaneously in a reversed multi-slot M = 4 batch: must be 0-ULP bit-identical!
            const int order[max_slots] = {3, 1, 0, 2};
            int hs4[max_slots], hp4[max_slots];
            std::vector<uint16_t> bq(max_slots * 4096), bk(max_slots * 256), bv(max_slots * 256), bg(max_slots * 4096);
            for (int r = 0; r < max_slots; ++r) {
                const int s = order[r];
                hs4[r] = s;
                hp4[r] = slot_len[s] - 1;
                std::copy(last_q[size_t(s)].begin(), last_q[size_t(s)].end(), bq.begin() + r * 4096);
                std::copy(last_k[size_t(s)].begin(), last_k[size_t(s)].end(), bk.begin() + r * 256);
                std::copy(last_v[size_t(s)].begin(), last_v[size_t(s)].end(), bv.begin() + r * 256);
                std::copy(last_g[size_t(s)].begin(), last_g[size_t(s)].end(), bg.begin() + r * 4096);
            }
            CU_TEST(cudaMemcpy(d_slots.ptr, hs4, sizeof(hs4), cudaMemcpyHostToDevice));
            CU_TEST(cudaMemcpy(d_pos.ptr, hp4, sizeof(hp4), cudaMemcpyHostToDevice));
            CU_TEST(cudaMemcpy(d_q.ptr, bq.data(), bq.size() * 2, cudaMemcpyHostToDevice));
            CU_TEST(cudaMemcpy(d_k.ptr, bk.data(), bk.size() * 2, cudaMemcpyHostToDevice));
            CU_TEST(cudaMemcpy(d_v.ptr, bv.data(), bv.size() * 2, cudaMemcpyHostToDevice));
            CU_TEST(cudaMemcpy(d_gate.ptr, bg.data(), bg.size() * 2, cudaMemcpyHostToDevice));
            const auto sub4 = t::build_paged_subruns(is_global, max_slots, hs4, hp4);
            t::paged_attention8(kv, layer, heads, max_slots, d_slots.as<int>(), d_pos.as<int>(), sub4,
                                d_q.as<B>(), d_k.as<B>(), d_v.as<B>(), d_gate.as<B>(), d_out.as<B>(),
                                d_means.as<t::Mean>(), max_means, nullptr);
            std::vector<uint16_t> batched_out(max_slots * 4096);
            CU_TEST(cudaMemcpy(batched_out.data(), d_out.ptr, batched_out.size() * 2, cudaMemcpyDeviceToHost));
            for (int r = 0; r < max_slots; ++r) {
                const int s = order[r];
                std::vector<uint16_t> row_out(batched_out.begin() + r * 4096, batched_out.begin() + (r + 1) * 4096);
                require_true(row_out == single_out[size_t(s)],
                             "0-ULP mismatch between M=4 multi-slot batch and M=1 single-slot on slot " +
                             std::to_string(s) + " layer " + std::to_string(layer));
            }
        }

        // Test local SWA ring snapshot save/restore round-trip on slot 1 page 0.
        std::vector<char> snap(t::paged_local_page_snapshot_bytes(groups));
        t::copy_paged_local_page_snapshot(kv, 1, 0, snap.data(), false, nullptr);
        CU_TEST(cudaMemset(d_local_pool.ptr, 0, size_t(max_slots) * t::kLocalLayers * (t::ring8 / 32) * groups * sizeof(t::KVBlock)));
        t::copy_paged_local_page_snapshot(kv, 1, 0, snap.data(), true, nullptr);
        CU_TEST(cudaDeviceSynchronize());
    }
}

void test_tp_gathered_shards_and_collectives() {
    // 1. Verify shard partition invariants for ng = 1, 2, 3.
    for (int ng : {1, 2, 3}) {
        int o_off = 0, f_off = 0, h_off = 0, q_off = 0, kv_off = 0, g_off = 0;
        for (int r = 0; r < ng; ++r) {
            const auto os = tg::o_down_shard(r, ng);
            const auto fs = tg::ffn_shard(r, ng);
            const auto hs = tg::head_shard(r, ng);
            const auto as = tg::attn_shard(r, ng);
            require_true(os.offset == o_off && os.count > 0 && (os.count % 128) == 0, "bad o_down_shard");
            require_true(fs.offset == f_off && fs.count > 0 && (fs.count % 128) == 0, "bad ffn_shard");
            require_true(hs.offset == h_off && hs.count > 0 && (hs.count % 64) == 0, "bad head_shard");
            o_off += os.count;
            f_off += fs.count;
            h_off += hs.count;
            if (as.has_qkv) {
                require_true(as.q_offset == q_off && as.kv_offset == kv_off, "bad attn qkv offset");
                q_off += as.q_rows;
                kv_off += as.kv_rows;
            }
            if (as.has_gate) {
                require_true(as.gate_offset == g_off, "bad attn gate offset");
                g_off += as.gate_rows;
            }
        }
        require_true(o_off == 6656 && f_off == 19968 && h_off == 202048, "shard totals mismatch");
        require_true(q_off == 4096 && kv_off == 256 && g_off == 4096, "attn shard totals mismatch");
    }

    // 2. If >= 2 GPUs are visible, exercise tp_gathered::Group collectives in both P2P and pinned-host modes!
    int dev_count = 0;
    CU_TEST(cudaGetDeviceCount(&dev_count));
    for (int ng : {2, 3}) {
        if (dev_count < ng) continue;
        std::vector<int> devs(static_cast<size_t>(ng));
        for (int i = 0; i < ng; ++i) devs[size_t(i)] = i;

        for (bool allow_p2p : {false, true}) {
            tg::Group grp;
            require_true(grp.init(devs, allow_p2p), "tp_gathered::Group::init failed");

            constexpr int rows = 1029; // exercises multi-slice (>512 rows) 2-bank alternating epochs!
            const int w0 = tg::o_down_shard(0, ng).count;
            const int w1 = tg::o_down_shard(1, ng).count;
            const int w2 = ng == 3 ? tg::o_down_shard(2, ng).count : 0;
            const int total_w = w0 + w1 + w2;

            std::vector<uint16_t> expected(size_t(rows) * total_w);
            for (size_t i = 0; i < expected.size(); ++i) {
                expected[i] = f32_to_bf16_bits(float(int(i % 251) - 125) * 0.125f);
            }

            std::vector<std::vector<uint16_t>> got(size_t(ng), std::vector<uint16_t>(size_t(rows) * total_w));
            std::vector<glimmer::draft::Candidate> cand_got(static_cast<size_t>(ng));

            #pragma omp parallel for num_threads(ng) schedule(static, 1)
            for (int r = 0; r < ng; ++r) {
                CU_TEST(cudaSetDevice(devs[size_t(r)]));
                cudaStream_t st{};
                CU_TEST(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                const auto sh = tg::o_down_shard(r, ng);
                std::vector<uint16_t> local_in(size_t(rows) * sh.count);
                for (int row = 0; row < rows; ++row) {
                    std::memcpy(local_in.data() + size_t(row) * sh.count,
                                expected.data() + size_t(row) * total_w + sh.offset,
                                size_t(sh.count) * 2);
                }
                DevBuf d_src(local_in.size() * 2);
                DevBuf d_dst(expected.size() * 2);
                CU_TEST(cudaMemcpyAsync(d_src.ptr, local_in.data(), local_in.size() * 2, cudaMemcpyHostToDevice, st));
                // Run twice back-to-back to exercise alternating 2-bank epochs!
                CU_TEST(tg::all_gather_bf16(grp[r], d_src.as<B>(), d_dst.as<B>(), rows, w0, w1, w2, st));
                CU_TEST(tg::all_gather_bf16(grp[r], d_src.as<B>(), d_dst.as<B>(), rows, w0, w1, w2, st));
                CU_TEST(cudaMemcpyAsync(got[size_t(r)].data(), d_dst.ptr, expected.size() * 2, cudaMemcpyDeviceToHost, st));

                tg::GumbelItem h_gi{10.0 + 0.5 * double(r), 1000 + r, 0};
                DevBuf d_gi(sizeof(tg::GumbelItem));
                DevBuf d_cand(sizeof(glimmer::draft::Candidate));
                CU_TEST(cudaMemcpyAsync(d_gi.ptr, &h_gi, sizeof(h_gi), cudaMemcpyHostToDevice, st));
                CU_TEST(tg::merge_gumbel(grp[r], d_gi.as<tg::GumbelItem>(), d_cand.as<glimmer::draft::Candidate>(), 1, st));
                CU_TEST(cudaMemcpyAsync(&cand_got[size_t(r)], d_cand.ptr, sizeof(glimmer::draft::Candidate), cudaMemcpyDeviceToHost, st));

                CU_TEST(cudaStreamSynchronize(st));
                CU_TEST(cudaStreamDestroy(st));
            }
            require_true(grp.healthy(), "tp_gathered::Group unhealthy after exchange");
            for (int r = 0; r < ng; ++r) {
                require_true(got[size_t(r)] == expected, "all_gather_bf16 bit mismatch on rank " + std::to_string(r));
                require_true(cand_got[size_t(r)].id == 1000 + (ng - 1), "merge_gumbel winner mismatch");
            }

            if (ng == 3) {
                // Verify TP3 exchange_attn_tp3 produces 0-ULP identical bits to BF16(float(u) * float(sig))!
                std::vector<uint16_t> h_u0(rows * 2048), h_u2(rows * 2048), h_g(rows * 4096), h_sig(rows * 4096);
                for (int i = 0; i < rows * 2048; ++i) {
                    h_u0[size_t(i)] = f32_to_bf16_bits(float((i % 97) - 48) * 0.05f);
                    h_u2[size_t(i)] = f32_to_bf16_bits(float((i % 89) - 44) * 0.05f);
                }
                for (int i = 0; i < rows * 4096; ++i) {
                    const float gv = float((i % 71) - 35) * 0.1f;
                    h_g[size_t(i)] = f32_to_bf16_bits(gv);
                    const float bg = bf16_bits_to_f32(h_g[size_t(i)]);
                    h_sig[size_t(i)] = f32_to_bf16_bits(1.0f / (1.0f + std::exp(-bg)));
                }
                std::vector<uint16_t> ref_tp3(rows * 4096);
                for (int row = 0; row < rows; ++row) {
                    for (int c = 0; c < 4096; ++c) {
                        const uint16_t ub = (c < 2048) ? h_u0[size_t(row) * 2048 + c]
                                                       : h_u2[size_t(row) * 2048 + (c - 2048)];
                        const float prod = bf16_bits_to_f32(ub) * bf16_bits_to_f32(h_sig[size_t(row) * 4096 + c]);
                        ref_tp3[size_t(row) * 4096 + c] = f32_to_bf16_bits(prod);
                    }
                }
                std::vector<std::vector<uint16_t>> tp3_out(3, std::vector<uint16_t>(rows * 4096));
                #pragma omp parallel for num_threads(3) schedule(static, 1)
                for (int r = 0; r < 3; ++r) {
                    CU_TEST(cudaSetDevice(devs[size_t(r)]));
                    cudaStream_t st{};
                    CU_TEST(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                    DevBuf d_part(rows * 4096 * 2);
                    DevBuf d_full(rows * 4096 * 2);
                    if (r == 0) {
                        CU_TEST(cudaMemcpyAsync(d_part.ptr, h_u0.data(), h_u0.size() * 2, cudaMemcpyHostToDevice, st));
                    } else if (r == 2) {
                        CU_TEST(cudaMemcpyAsync(d_part.ptr, h_u2.data(), h_u2.size() * 2, cudaMemcpyHostToDevice, st));
                    } else {
                        DevBuf d_gate_in(h_g.size() * 2);
                        CU_TEST(cudaMemcpyAsync(d_gate_in.ptr, h_g.data(), h_g.size() * 2, cudaMemcpyHostToDevice, st));
                        CU_TEST(tg::compute_gate_sigmoid(d_gate_in.as<B>(), d_part.as<B>(), rows * 4096, st));
                    }
                    CU_TEST(tg::exchange_attn_tp3(grp[r], d_part.as<B>(), d_full.as<B>(), rows, st));
                    CU_TEST(cudaMemcpyAsync(tp3_out[size_t(r)].data(), d_full.ptr, ref_tp3.size() * 2, cudaMemcpyDeviceToHost, st));
                    CU_TEST(cudaStreamSynchronize(st));
                    CU_TEST(cudaStreamDestroy(st));
                }
                for (int r = 0; r < 3; ++r) {
                    require_true(tp3_out[size_t(r)] == ref_tp3,
                                 "exchange_attn_tp3 0-ULP mismatch on rank " + std::to_string(r));
                }
            }
        }
        CU_TEST(cudaSetDevice(0));
    }
}

} // namespace

int main() try {
    CU_TEST(cudaSetDevice(0));
    test_fast_prefill_kernels();
    std::cout << "[OK] FastPrefill kernels (Q8_0, Q4_K, Q6_K, IQ3_XXS, ragged M, fused norm + SwiGLU)\n";
    test_paged_attention_bit_exact_isolation();
    std::cout << "[OK] Paged attention 0-ULP bit-exact isolation (Q8 & Q4, local SWA & global, M=1 vs M=4 vs M=64)\n";
    test_tp_gathered_shards_and_collectives();
    std::cout << "[OK] TP2/TP3 gathered shard partitions and collectives\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
}
