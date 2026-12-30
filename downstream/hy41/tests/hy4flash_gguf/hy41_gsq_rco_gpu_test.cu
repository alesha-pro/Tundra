// SPDX-License-Identifier: MIT
// CUDA sm_86 parity tests for ISTA-DASLab Hy4.1-flash GSQ-RCO quantization
// formats across dense decode (head_product), dense prefill (dequant_f16/f32),
// and routed MoE decode + INT8 tensor-core prefill (sm86::run & dense_int8).
#include "own/hy41_moe.hpp"
#include "pgemm/dense_gemm.hpp"
#include "pgemm/sm86_window.cuh"
#include "strata/hy41/attention.hpp"
#include "strata/hy41/cpu/own_rows.hpp"
#include "strata/hy41/own_decode.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/tp/sharded_head.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::hy41_flash;

namespace {

void checked(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
}

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("hy41_gsq_rco_gpu_test failed: " + msg);
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (count) checked(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    }
    explicit DevBuf(const std::vector<T>& v) : DevBuf(v.size()) {
        if (!v.empty()) checked(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    DevBuf(const DevBuf&) = delete;
    ~DevBuf() { if (p) cudaFree(p); }
    void download(std::vector<T>& dst, cudaStream_t s) const {
        dst.resize(n);
        checked(cudaMemcpyAsync(dst.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s), "D2H");
        checked(cudaStreamSynchronize(s), "sync");
    }
};

void fill_valid_weights(int type, std::vector<uint8_t>& buf, std::mt19937& rng) {
    for (uint8_t& b : buf) b = static_cast<uint8_t>(rng());
    const int bb = sm86::block_bytes(type);
    require(bb > 0, "valid block_bytes for type " + std::to_string(type));
    for (size_t off = 0; off < buf.size(); off += size_t(bb)) {
        auto put_h = [&](size_t at, float v) {
            const uint16_t h = strata::quant::fp32_to_fp16(v);
            buf[off + at] = static_cast<uint8_t>(h & 0xffu);
            buf[off + at + 1] = static_cast<uint8_t>(h >> 8);
        };
        const float d = (int(rng() % 200) - 100) / 1000.f;
        const float d2 = (int(rng() % 200) - 100) / 1000.f;
        if (type == 41) {
            put_h(0, d);
            put_h(18, d2);
        } else if (type == 10) {
            for (int g = 0; g < 8; ++g) {
                buf[off + 2 * g] = static_cast<uint8_t>((rng() & 15) | (((g + 2) & 15) << 4));
                buf[off + 2 * g + 1] = static_cast<uint8_t>((rng() & 15) | (((14 - g) & 15) << 4));
            }
            put_h(80, d);
            put_h(82, d2);
        } else if (type == 11) {
            put_h(108, d);
        } else if (type == 12 || type == 13) {
            put_h(0, d);
            put_h(2, d2);
        } else {
            put_h(0, d);
        }
    }
}

bool dequant_row_exact_ref(int type, const uint8_t* row, int K, std::vector<double>& out) {
    out.resize(K);
    const int nsb = K / 256;
    if (type == 41) {
        for (int sb = 0; sb < nsb; ++sb) {
            for (int sub = 0; sub < 2; ++sub) {
                const uint8_t* p = row + sb * 36 + sub * 18;
                const double d = strata::quant::fp16_to_fp32(uint16_t(p[0] | (uint16_t(p[1]) << 8)));
                for (int j = 0; j < 128; ++j) {
                    const int bit = (p[2 + (j >> 3)] >> (j & 7)) & 1;
                    out[sb * 256 + sub * 128 + j] = bit ? d : -d;
                }
            }
        }
        return true;
    }
    if (type == 10) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + sb * 84;
            const double d = strata::quant::fp16_to_fp32(uint16_t(p[80] | (uint16_t(p[81]) << 8)));
            const double dmin = strata::quant::fp16_to_fp32(uint16_t(p[82] | (uint16_t(p[83]) << 8)));
            const uint8_t* qs = p + 16;
            int idx = sb * 256, is = 0;
            for (int half = 0; half < 2; ++half) {
                for (int sh = 0; sh < 8; sh += 2) {
                    const uint8_t s0 = p[is++];
                    for (int l = 0; l < 16; ++l)
                        out[idx++] = d * (s0 & 15) * ((qs[l] >> sh) & 3) - dmin * (s0 >> 4);
                    const uint8_t s1 = p[is++];
                    for (int l = 0; l < 16; ++l)
                        out[idx++] = d * (s1 & 15) * ((qs[16 + l] >> sh) & 3) - dmin * (s1 >> 4);
                }
                qs += 32;
            }
        }
        return true;
    }
    return false;
}

void test_dense_dequant_and_decode(cudaStream_t stream) {
    std::mt19937 rng(1222);
    const int types[] = {10, 11, 12, 13, 16, 17, 18, 21, 22, 23, 41};
    constexpr int K = 512, R = 64, N = 4;
    std::vector<float> x(N * K);
    for (float& v : x) v = (int(rng() % 201) - 100) / 64.f;
    DevBuf<float> dx(x);
    DevBuf<uint8_t> dq8(own::act_size(K, N));
    own::quantize_act(dx.p, dq8.p, K, N, stream);

    const auto& cpu_sc = cpu::own_rows::scalar_kernels();
    std::vector<std::vector<uint8_t>> cpu_acts(N, std::vector<uint8_t>((K / 32) * 40));
    std::vector<const void*> cpu_act_ptrs(N);
    for (int t = 0; t < N; ++t) {
        cpu_sc.quant(x.data() + t * K, K, cpu_acts[t].data());
        cpu_act_ptrs[t] = cpu_acts[t].data();
    }

    for (int type : types) {
        require(pgemm::dequant_supported(type), "pgemm::dequant_supported(" + std::to_string(type) + ")");
        require(strata::tp::head_supported(type), "tp::head_supported(" + std::to_string(type) + ")");
        require(cpu::own_rows::type_supported(type), "cpu::own_rows::type_supported(" + std::to_string(type) + ")");
        const size_t rb = size_t(K / 256) * sm86::block_bytes(type);
        std::vector<uint8_t> w(R * rb);
        fill_valid_weights(type, w, rng);
        DevBuf<uint8_t> dw(w);

        // 1. dequant_f32 and dequant_f16 parity (and exact bit-level reference for Q1_0/Q2_K).
        DevBuf<float> df32(R * K);
        DevBuf<uint16_t> df16(R * K);
        require(pgemm::dequant_f32(type, dw.p, 0, R, K, df32.p, stream), "dequant_f32");
        require(pgemm::dequant_f16(type, dw.p, 0, R, K, df16.p, stream), "dequant_f16");
        std::vector<float> hf32;
        std::vector<uint16_t> hf16;
        df32.download(hf32, stream);
        df16.download(hf16, stream);

        std::vector<std::vector<double>> wref(R);
        for (int r = 0; r < R; ++r) {
            const bool exact = dequant_row_exact_ref(type, w.data() + r * rb, K, wref[r]);
            if (!exact) {
                wref[r].resize(K);
                for (int c = 0; c < K; ++c) wref[r][c] = double(hf32[r * K + c]);
            }
            for (int c = 0; c < K; ++c) {
                const double ref = wref[r][c];
                require(std::isfinite(hf32[r * K + c]), "nonfinite dequant_f32 type=" + std::to_string(type));
                if (exact) {
                    require(std::fabs(double(hf32[r * K + c]) - ref) <= 1e-5 * std::max(1.0, std::fabs(ref)),
                            "dequant_f32 mismatch type=" + std::to_string(type));
                }
                const double f16v = strata::quant::fp16_to_fp32(hf16[r * K + c]);
                require(std::fabs(f16v - ref) <= 2e-3 * std::max(1.0, std::fabs(ref)),
                        "dequant_f16 mismatch type=" + std::to_string(type));
            }
        }

        // 2. Independent CPU own_rows reference, tp::head_product (n=1 and n=4), and sm86::dense_int8.
        std::vector<std::vector<float>> cpu_out(N, std::vector<float>(R));
        std::vector<float*> cpu_out_ptrs(N);
        for (int t = 0; t < N; ++t) cpu_out_ptrs[t] = cpu_out[t].data();
        cpu_sc.for_type(type)(w.data(), rb, K, cpu_act_ptrs.data(), N, 0, R, cpu_out_ptrs.data());

        DevBuf<float> dy1(R), dy4(N * R), dya(N * R);
        strata::tp::head_product(type, dw.p, dq8.p, dy1.p, K, R, 1, stream);
        strata::tp::head_product(type, dw.p, dq8.p, dy4.p, K, R, N, stream);
        DevBuf<uint8_t> dpack(size_t(N) * K * 2);
        sm86::dense_int8(type, dw.p, dx.p, K, R, N, dya.p, dpack.p, stream);

        std::vector<float> hy1, hy4, hya;
        dy1.download(hy1, stream);
        dy4.download(hy4, stream);
        dya.download(hya, stream);

        for (int t = 0; t < N; ++t) {
            for (int r = 0; r < R; ++r) {
                double ref = 0.0, norm = 0.0;
                for (int c = 0; c < K; ++c) {
                    ref += wref[r][c] * double(x[t * K + c]);
                    norm += std::fabs(wref[r][c] * double(x[t * K + c]));
                }
                const double tol = 0.025 * std::max(1.0, norm);
                if (t == 0)
                    require(std::fabs(double(hy1[r]) - double(hy4[r])) <= 1e-5,
                            "head_product n=1 vs n=4 mismatch type=" + std::to_string(type));
                require(std::fabs(double(hy4[t * R + r]) - double(cpu_out[t][r])) <= 1e-3 * std::max(1.0, norm),
                        "head_product vs CPU own_rows mismatch type=" + std::to_string(type));
                require(std::fabs(double(hy4[t * R + r]) - ref) <= tol,
                        "head_product vs FP64 dot mismatch type=" + std::to_string(type));
                require(std::fabs(double(hya[t * R + r]) - ref) <= tol,
                        "sm86::dense_int8 vs FP64 dot mismatch type=" + std::to_string(type));
            }
        }
    }
    std::printf("dense dequant + head_product + dense_int8 parity PASSED for all 11 lowbit types\n");
}

void test_moe_asymmetric_decode_and_prefill(cudaStream_t stream) {
    set_env_var("STRATA_HY41_MOE_TC", "int8");
    set_env_var("STRATA_HY41_FUSED_MOE", "1");
    std::mt19937 rng(4242);

    // All 32 exact (gate/up, down) pairs across the 4 official GSQ-RCO manifests.
    const std::pair<int, int> combos[] = {
        {10, 10}, {10, 11}, {10, 13},
        {11, 10}, {11, 11}, {11, 12}, {11, 23},
        {16, 16}, {16, 17}, {16, 22}, {16, 41},
        {17, 16}, {17, 17}, {17, 18}, {17, 21}, {17, 22},
        {18, 17}, {18, 18}, {18, 21}, {18, 22},
        {21, 18}, {21, 21}, {21, 22},
        {22, 16}, {22, 17}, {22, 18}, {22, 21}, {22, 22},
        {23, 11}, {23, 23},
        {41, 16}, {41, 41},
    };

    constexpr int slots = 2;
    std::vector<int> map(sm86::E, -1);
    map[0] = 0;
    map[1] = 1;
    DevBuf<int> dmap(map);

    double worst_rel = 0.0;
    for (auto [gu, dn] : combos) {
        std::vector<uint8_t> wg(slots * sm86::bytes(gu)), wu(slots * sm86::bytes(gu)), wd(slots * sm86::bytes(dn));
        fill_valid_weights(gu, wg, rng);
        fill_valid_weights(gu, wu, rng);
        fill_valid_weights(dn, wd, rng);
        DevBuf<uint8_t> dwg(wg), dwu(wu), dwd(wd);
        ExpertGroup planes{dwg.p, sm86::bytes(gu), dwu.p, sm86::bytes(gu), dwd.p, sm86::bytes(dn)};

        // Compare m=1 decode, m=4 verify decode, and m=257 INT8 tensor-core prefill on token 0.
        std::vector<float> x(257 * sm86::D);
        for (float& v : x) v = (int(rng() % 201) - 100) / 128.f;
        std::vector<int> ids(257 * sm86::K);
        for (int t = 0; t < 257; ++t)
            for (int k = 0; k < sm86::K; ++k)
                ids[t * sm86::K + k] = (k < 2) ? k : (2 + k); // only experts 0, 1 resident

        DevBuf<float> dx(x);
        DevBuf<int> dids(ids);
        DevBuf<uint8_t> dwork(sm86::scratch(257));
        DevBuf<float> dp1(1 * sm86::K * sm86::D), dp4(4 * sm86::K * sm86::D), dp257(257 * sm86::K * sm86::D);
        checked(cudaMemsetAsync(dp1.p, 0, dp1.n * 4, stream), "zero p1");
        checked(cudaMemsetAsync(dp4.p, 0, dp4.n * 4, stream), "zero p4");
        checked(cudaMemsetAsync(dp257.p, 0, dp257.n * 4, stream), "zero p257");

        sm86::run(planes, gu, dn, dx.p, dids.p, dmap.p, dp1.p, 1, 10.f, dwork.p, stream);
        sm86::run(planes, gu, dn, dx.p, dids.p, dmap.p, dp4.p, 4, 10.f, dwork.p, stream);
        sm86::run(planes, gu, dn, dx.p, dids.p, dmap.p, dp257.p, 257, 10.f, dwork.p, stream);

        std::vector<float> h1, h4, h257;
        dp1.download(h1, stream);
        dp4.download(h4, stream);
        dp257.download(h257, stream);

        double max_abs = 0.0, max_diff_4 = 0.0, max_diff = 0.0;
        for (int k = 0; k < 2; ++k) {
            for (int d = 0; d < sm86::D; ++d) {
                const float a = h1[k * sm86::D + d];
                const float b4 = h4[k * sm86::D + d];
                const float b = h257[k * sm86::D + d];
                require(std::isfinite(a) && std::isfinite(b4) && std::isfinite(b),
                        "nonfinite MoE output for (" + std::to_string(gu) + "," + std::to_string(dn) + ")");
                max_abs = std::max(max_abs, std::fabs(double(a)));
                max_diff_4 = std::max(max_diff_4, std::fabs(double(a) - double(b4)));
                max_diff = std::max(max_diff, std::fabs(double(a) - double(b)));
            }
        }
        require(max_abs > 1e-4, "zero MoE output for (" + std::to_string(gu) + "," + std::to_string(dn) + ")");
        require(max_diff_4 <= 1e-4 * max_abs + 1e-5,
                "decode m=1 vs m=4 mismatch (" + std::to_string(gu) + "," + std::to_string(dn) +
                "): max_diff=" + std::to_string(max_diff_4));
        // Decode uses FP16 Q8 scales, IMMA uses FP32 scales; expect close agreement.
        require(max_diff <= 0.02 * max_abs + 1e-3,
                "decode vs IMMA prefill mismatch (" + std::to_string(gu) + "," + std::to_string(dn) +
                "): max_diff=" + std::to_string(max_diff) + " max_abs=" + std::to_string(max_abs));
        worst_rel = std::max(worst_rel, max_diff / max_abs);
    }
    std::printf("MoE all 32 manifest pairs (m=1, m=4, m=257) PASSED (worst_rel=%.6f)\n", worst_rel);
}

void test_iq4_window(cudaStream_t stream) {
    std::mt19937 rng(735);
    for (int k : {512, 3072, 4096, 8192, 16384}) {
        constexpr int rows = 32;
        std::vector<uint8_t> bits(rows * (k / 256) * sm86::block_bytes(23));
        fill_valid_weights(23, bits, rng);
        std::vector<float> x(k * 8);
        for (float& v : x) v = (int(rng() % 1024) - 512) / 413.f;
        DevBuf<uint8_t> w(bits), q(own::act_size(k, 8));
        DevBuf<float> dx(x);
        own::quantize_act(dx.p, q.p, k, 8, stream);
        for (int n = 1; n <= 8; ++n) {
            DevBuf<float> a(rows * n), b(rows * n);
            strata::tp::head_product(23, w.p, q.p, a.p, k, rows, n, stream);
            sm86::window::apply(23, w.p, q.p, b.p, k, rows, n, stream);
            std::vector<float> ref, got;
            a.download(ref, stream);
            b.download(got, stream);
            require(!std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)), "IQ4_XS window mismatch");
        }
    }
}

void test_bf16_prompt(cudaStream_t stream) {
    std::mt19937 rng(414);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (int k : {192, 512, 3072}) {
        constexpr int heads = 3, rows = 96, tokens = 51;
        std::vector<float> x(heads * tokens * k), weights(heads * rows * k);
        std::vector<uint16_t> w(weights.size());
        for (float& v : x) v = dist(rng);
        for (size_t i = 0; i < w.size(); ++i) {
            float f = dist(rng);
            uint32_t u;
            std::memcpy(&u, &f, sizeof(f));
            w[i] = uint16_t(u >> 16);
            u &= 0xffff0000u;
            std::memcpy(&weights[i], &u, sizeof(f));
        }
        DevBuf<float> dx(x), dy(heads * tokens * rows);
        DevBuf<uint16_t> dw(w);
        require(!own::bf16_prompt(dx.p, dw.p, dy.p, k, rows, heads, 8, stream), "verify shape");
        require(own::bf16_prompt(dx.p, dw.p, dy.p, k, rows, heads, tokens, stream), "BF16 prompt launch");
        std::vector<float> got;
        dy.download(got, stream);
        double peak = 0;
        for (int h = 0; h < heads; ++h)
            for (int t = 0; t < tokens; ++t)
                for (int r = 0; r < rows; ++r) {
                    double ref = 0;
                    for (int i = 0; i < k; ++i)
                        ref += double(x[(h*tokens+t)*k+i]) * weights[(h*rows+r)*k+i];
                    const double error = std::fabs(double(got[(h*tokens+t)*rows+r]) - ref);
                    require(error < 1e-4, "BF16 prompt FP64 error");
                    peak = (std::max)(peak, error);
                }
        std::printf("BF16 prompt K=%d peak absolute error %.9g\n", k, peak);
    }
}

void test_bf16_mla_per_query(cudaStream_t stream) {
    require(mla_per_query_supported(512, 64, 32, true, 30, 30),
            "mla_per_query_supported must accept BF16 wk_b/wv_b");

    std::mt19937 rng(0xBF160001u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto to_bf16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return uint16_t(u >> 16);
    };
    auto from_bf16 = [](uint16_t h) -> float {
        uint32_t u = uint32_t(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    const int qk_head = 256, nope = 192, kv_lora = 512, v_head = 256, n_head = 4;
    std::vector<uint16_t> h_wk(std::size_t(n_head) * kv_lora * nope);
    for (uint16_t& b : h_wk) b = to_bf16(dist(rng));
    std::vector<uint16_t> h_wv(std::size_t(n_head) * v_head * kv_lora);
    for (uint16_t& b : h_wv) b = to_bf16(dist(rng));
    DevBuf<uint16_t> d_wk(h_wk), d_wv(h_wv);

    // Verify both K (mla_absorb) and V (mla_project_values) across T=1..16 with 0-ULP parity vs own::bf16_gemv_cols.
    for (int n_tok = 1; n_tok <= 16; ++n_tok) {
        std::vector<int32_t> h_head_of(n_head * n_tok);
        for (int i = 0; i < n_head * n_tok; ++i) h_head_of[i] = i / n_tok;
        DevBuf<int32_t> d_head_of(h_head_of);

        // 1. K: mla_absorb (per_query vs std vs own::bf16_gemv_cols)
        std::vector<float> h_q(std::size_t(qk_head) * n_head * n_tok);
        for (float& v : h_q) v = dist(rng);
        DevBuf<float> d_q(h_q);
        DevBuf<float> d_out_pq(std::size_t(kv_lora) * n_tok * n_head);
        DevBuf<float> d_out_std(std::size_t(kv_lora) * n_tok * n_head);
        DevBuf<float> d_ref_k(std::size_t(kv_lora) * n_tok * n_head);
        DevBuf<uint8_t> d_sc(mla_absorb_scratch_bytes(nope, n_tok, n_head));

        MlaPerQuery pq{};
        pq.head_of = d_head_of.p;
        mla_absorb(d_q.p, d_wk.p, 30, qk_head, nope, kv_lora, n_head, n_tok, d_out_pq.p, d_sc.p, stream, &pq);
        mla_absorb(d_q.p, d_wk.p, 30, qk_head, nope, kv_lora, n_head, n_tok, d_out_std.p, d_sc.p, stream, nullptr);
        std::vector<float> h_gath_k(std::size_t(nope) * n_tok * n_head);
        for (int h = 0; h < n_head; ++h)
            for (int t = 0; t < n_tok; ++t)
                std::memcpy(h_gath_k.data() + (std::size_t(h) * n_tok + t) * nope,
                            h_q.data() + (std::size_t(t) * n_head + h) * qk_head,
                            nope * sizeof(float));
        DevBuf<float> d_gath_k(h_gath_k);
        for (int h = 0; h < n_head; ++h)
            own::bf16_gemv_cols(d_gath_k.p + std::size_t(h) * n_tok * nope,
                                d_wk.p + std::size_t(h) * kv_lora * nope,
                                d_ref_k.p + std::size_t(h) * n_tok * kv_lora,
                                nope, kv_lora, n_tok, stream);
        std::vector<float> out_pq, out_std, ref_k;
        d_out_pq.download(out_pq, stream);
        d_out_std.download(out_std, stream);
        d_ref_k.download(ref_k, stream);
        for (std::size_t i = 0; i < out_pq.size(); ++i) {
            require(std::memcmp(&out_pq[i], &out_std[i], sizeof(float)) == 0,
                    "bf16 mla_absorb pq vs std mismatch at T=" + std::to_string(n_tok));
            require(std::memcmp(&out_pq[i], &ref_k[i], sizeof(float)) == 0,
                    "bf16 mla_absorb vs own::bf16_gemv_cols 0-ULP mismatch at T=" + std::to_string(n_tok));
        }

        // 2. V: mla_project_values vs own::bf16_gemv_cols (0 ULP) and FP64 reference
        std::vector<float> h_rows(std::size_t(kv_lora) * n_head * n_tok);
        for (float& v : h_rows) v = dist(rng);
        DevBuf<float> d_rows(h_rows), d_ws(h_rows.size()), d_vout(std::size_t(v_head) * n_head * n_tok);
        DevBuf<float> d_ref_v(std::size_t(v_head) * n_tok * n_head);
        DevBuf<uint8_t> d_vsc(std::size_t(v_head) * n_head * n_tok * sizeof(float) + 1024);
        mla_project_values(d_rows.p, d_ws.p, d_wv.p, 30, kv_lora, v_head, n_head, n_tok,
                           d_head_of.p, d_vout.p, d_vsc.p, stream);
        for (int h = 0; h < n_head; ++h)
            own::bf16_gemv_cols(d_ws.p + std::size_t(h) * n_tok * kv_lora,
                                d_wv.p + std::size_t(h) * v_head * kv_lora,
                                d_ref_v.p + std::size_t(h) * n_tok * v_head,
                                kv_lora, v_head, n_tok, stream);
        std::vector<float> h_vout, ref_v;
        d_vout.download(h_vout, stream);
        d_ref_v.download(ref_v, stream);
        double max_err = 0.0;
        for (int t = 0; t < n_tok; ++t) {
            for (int h = 0; h < n_head; ++h) {
                const float* row = h_rows.data() + (std::size_t(t) * n_head + h) * kv_lora;
                for (int o = 0; o < v_head; ++o) {
                    const float got = h_vout[(std::size_t(t) * n_head + h) * v_head + o];
                    const float exp = ref_v[(std::size_t(h) * n_tok + t) * v_head + o];
                    require(std::memcmp(&got, &exp, sizeof(float)) == 0,
                            "bf16 mla_project_values vs own::bf16_gemv_cols 0-ULP mismatch at T=" + std::to_string(n_tok));
                    if (n_tok == 1 || n_tok == 8 || n_tok == 16) {
                        double ref = 0.0;
                        const uint16_t* wr = h_wv.data() + (std::size_t(h) * v_head + o) * kv_lora;
                        for (int k = 0; k < kv_lora; ++k) ref += double(row[k]) * double(from_bf16(wr[k]));
                        max_err = std::max(max_err, std::fabs(double(got) - ref));
                    }
                }
            }
        }
        require(max_err < 1e-4, "bf16 mla_project_values FP64 error too high at T=" + std::to_string(n_tok));
    }
    std::printf("BF16 MLA per-query K+V (T=1..16, 0-ULP parity) PASSED\n");
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    checked(cudaStreamCreate(&stream), "cudaStreamCreate");
    test_dense_dequant_and_decode(stream);
    test_moe_asymmetric_decode_and_prefill(stream);
    test_bf16_mla_per_query(stream);
    test_bf16_prompt(stream);
    test_iq4_window(stream);
    checked(cudaStreamDestroy(stream), "cudaStreamDestroy");
    std::printf("hy41_gsq_rco_gpu_test: ALL PASSED\n");
    return 0;
}
