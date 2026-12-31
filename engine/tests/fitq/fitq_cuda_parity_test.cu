// SPDX-License-Identifier: MIT
// tests/fitq/fitq_cuda_parity_test.cu - Model-agnostic FITQ 2.0 CUDA parity test.
//
// Exits 77 (CTest SKIP) when no CUDA device is available.
// Verifies bit-exact / FP32-tight parity between strata::kernels::fitq CUDA kernels and strata::quant::fitq
// CPU reference across:
//   1. All 15 FITQ 2.0 codes (fq0p5..fq6) + plain8
//   2. GPU dequantization (with rot_in and rot_out FWHT unrotation)
//   3. GPU linear forward decode (M=1, M=4 with Split-K) and prefill (M=64 via INT8 TC)
//   4. GPU grouped MoE forward with mixed per-expert codes (fused and separate gate/up)
#include "strata/artifact/fitq_reader.hpp"
#include "strata/kernels/fitq_cuda.hpp"
#include "strata/quant/fitq_codecs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::quant::fitq;
using namespace strata::kernels::fitq;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

std::vector<uint32_t> rand_words(size_t count, uint32_t seed) {
    std::vector<uint32_t> v(count);
    for (size_t i = 0; i < count; ++i) v[i] = xorshift32(seed);
    return v;
}

std::vector<float> rand_f32(size_t count, uint32_t seed, float scale = 0.5f) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        const float u = static_cast<float>(xorshift32(seed) & 0xFFFFu) / 32768.0f - 1.0f;
        v[i] = u * scale;
    }
    return v;
}

// Strict parity helper: fails immediately on any non-finite (NaN / Inf) element in ref or got.
bool check_parity_f32(const float* ref, const float* got, size_t count,
                      double rel_tol, double abs_tol, const char* label) {
    double max_diff = 0.0;
    double max_ref = 1e-6;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite element at index %zu (ref=%g got=%g)\n",
                         label, i, static_cast<double>(ref[i]), static_cast<double>(got[i]));
            ++g_failures;
            return false;
        }
        const double d = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        const double ar = std::fabs(static_cast<double>(ref[i]));
        if (d > max_diff) max_diff = d;
        if (ar > max_ref) max_ref = ar;
    }
    if (max_diff > rel_tol * max_ref + abs_tol) {
        std::fprintf(stderr, "FAIL %s: max_diff=%g max_ref=%g (limit=%g)\n",
                     label, max_diff, max_ref, rel_tol * max_ref + abs_tol);
        ++g_failures;
        return false;
    }
    return true;
}

void test_code_parity(FitqCode code, TileOrder order, uint32_t N, uint32_t K,
                      uint32_t rot_in, uint32_t rot_out, uint32_t a8_blk,
                      FitqWorkspace& ws, cudaStream_t stream) {
    const FitqCodeSpec* spec = code_spec(code);
    CHECK(spec != nullptr, "code_spec valid");
    if (!spec) return;

    const bool is_plain8 = (code == FitqCode::Plain8);
    const uint32_t seed = 0x12345u + static_cast<uint32_t>(code) * 997u + rot_in * 13u + rot_out * 7u;
    const size_t w_bytes = is_plain8
                               ? (static_cast<size_t>(N) * K)
                               : (static_cast<size_t>(N / 16u) * (K / 16u) * static_cast<size_t>(spec->W) * 4u);
    std::vector<uint8_t> h_w(w_bytes);
    {
        uint32_t s = seed;
        for (size_t i = 0; i < w_bytes; ++i) h_w[i] = static_cast<uint8_t>(xorshift32(s) & 0xFFu);
    }
    std::vector<float> h_srow_f32(N);
    {
        uint32_t s = seed ^ 0x55AAu;
        for (uint32_t r = 0; r < N; ++r) {
            h_srow_f32[r] = 0.05f + 0.15f * (static_cast<float>(xorshift32(s) & 0xFFu) / 255.0f);
        }
    }
    auto h_sin = rand_words((K + 31u) / 32u, seed ^ 0x1111u);
    auto h_sout = rand_words((N + 31u) / 32u, seed ^ 0x2222u);
    const float unit = is_plain8 ? 1.0f : 0.125f;

    FitqUploadMatrixDesc udesc{};
    udesc.code = code;
    udesc.src_order = order;
    udesc.N = N;
    udesc.K = K;
    udesc.rot_in = rot_in;
    udesc.rot_out = rot_out;
    udesc.a8_block_size = a8_blk;
    udesc.unit = unit;
    udesc.h_weights = h_w.data();
    udesc.weight_bytes = h_w.size();
    udesc.h_srow_fp32 = h_srow_f32.data();
    udesc.h_sign_in = (rot_in > 1u) ? h_sin.data() : nullptr;
    udesc.h_sign_out = (rot_out > 1u) ? h_sout.data() : nullptr;

    const size_t dev_bytes = fitq_matrix_device_bytes(udesc);
    void* d_mat_buf = nullptr;
    CHECK(cudaMalloc(&d_mat_buf, dev_bytes) == cudaSuccess, "cudaMalloc matrix");
    FitqDeviceMatrix dmat{};
    std::string err;
    CHECK(fitq_upload_matrix(udesc, d_mat_buf, dev_bytes, dmat, stream, err), "fitq_upload_matrix");

    // 1. Verify GPU dequantization against CPU reference
    {
        std::vector<float> cpu_rot(static_cast<size_t>(N) * K);
        std::vector<float> cpu_w(static_cast<size_t>(N) * K);
        const bool ok_dec = is_plain8
                                ? decode_plain8_matrix_rotated_f32(
                                      h_w.data(), udesc.h_srow_fp32, N, K, cpu_rot.data())
                                : decode_packed_matrix_rotated_f32(
                                      *spec, reinterpret_cast<const uint32_t*>(h_w.data()),
                                      udesc.h_srow_fp32, unit, order, N, K, cpu_rot.data());
        CHECK(ok_dec, "cpu rotated decode");
        CHECK(unrotate_matrix_f32(cpu_rot.data(), N, K, rot_in, udesc.h_sign_in,
                                  rot_out, udesc.h_sign_out, cpu_w.data()), "cpu unrotate");

        float* d_deq = nullptr;
        CHECK(cudaMalloc(&d_deq, cpu_w.size() * sizeof(float)) == cudaSuccess, "cudaMalloc deq");
        CHECK(fitq_dequant_matrix_f32(dmat, d_deq, stream, err), "fitq_dequant_matrix_f32");
        std::vector<float> gpu_w(cpu_w.size());
        CHECK(cudaMemcpyAsync(gpu_w.data(), d_deq, cpu_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
              "memcpy deq");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync deq");
        cudaFree(d_deq);

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "dequant %s (rot_in=%u rot_out=%u)", spec->name, rot_in, rot_out);
        check_parity_f32(cpu_w.data(), gpu_w.data(), cpu_w.size(), 0.0, 2e-4, lbl);
    }

    // 2. Verify GPU linear forward across decode (M=1, M=4, M=5, M=8, M=9) and prefill (M=64)
    for (uint32_t M : {1u, 4u, 5u, 8u, 9u, 64u}) {
        auto h_x = rand_f32(static_cast<size_t>(M) * K, seed ^ (M * 31u));
        std::vector<float> cpu_y(static_cast<size_t>(M) * N);
        CHECK(linear_forward_ref_f32(
                  *spec, h_w.data(), udesc.h_srow_fp32, unit, order,
                  M, N, K, rot_in, udesc.h_sign_in, rot_out, udesc.h_sign_out, a8_blk,
                  h_x.data(), cpu_y.data()),
              "cpu linear_forward_ref_f32");

        float* d_x = nullptr;
        float* d_y = nullptr;
        CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_x");
        CHECK(cudaMalloc(&d_y, cpu_y.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_y");
        CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
              "memcpy d_x");
        if (!fitq_linear_forward_f32(dmat, ws, d_x, d_y, M, false, false, stream, err)) {
            std::fprintf(stderr, "FAIL fitq_linear_forward_f32 %s M=%u: %s\n", spec->name, M, err.c_str());
            ++g_failures;
        }
        std::vector<float> gpu_y(cpu_y.size());
        CHECK(cudaMemcpyAsync(gpu_y.data(), d_y, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
              "memcpy d_y");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync linear");
        cudaFree(d_x);
        cudaFree(d_y);

        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "linear %s M=%u (rot_in=%u rot_out=%u a8=%u)",
                      spec->name, M, rot_in, rot_out, a8_blk);
        check_parity_f32(cpu_y.data(), gpu_y.data(), cpu_y.size(), 1e-3, 5e-4, lbl);
    }

    cudaFree(d_mat_buf);
}

void test_mixed_code_moe_parity(FitqWorkspace& ws, cudaStream_t stream) {
    constexpr uint32_t kExperts = 4;
    constexpr uint32_t kTopK = 2;
    constexpr uint32_t kHidden = 256;
    constexpr uint32_t kInter = 128;
    constexpr uint32_t kM = 3;
    static constexpr FitqCode kGuCodes[kExperts] = {
        FitqCode::Fq1p5, FitqCode::Fq3p5, FitqCode::Fq5, FitqCode::Fq6
    };
    static constexpr FitqCode kDnCodes[kExperts] = {
        FitqCode::Fq2, FitqCode::Fq4, FitqCode::Fq5p5, FitqCode::Plain8
    };

    auto h_gu_sin = rand_words(kHidden / 32u, 0xCAFEu);
    uint32_t* d_gu_sin = nullptr;
    CHECK(cudaMalloc(&d_gu_sin, h_gu_sin.size() * sizeof(uint32_t)) == cudaSuccess, "cudaMalloc gu_sin");
    CHECK(cudaMemcpyAsync(d_gu_sin, h_gu_sin.data(), h_gu_sin.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, stream) == cudaSuccess, "memcpy gu_sin");

    std::vector<void*> allocs;
    std::vector<FitqDeviceExpertDesc> h_gu_desc(kExperts), h_dn_desc(kExperts);
    std::vector<std::vector<uint8_t>> gu_w(kExperts), dn_w(kExperts);
    std::vector<std::vector<float>> gu_sr(kExperts), dn_sr(kExperts);
    std::vector<std::vector<uint32_t>> dn_sin(kExperts), gu_sout(kExperts), dn_sout(kExperts);

    FitqMoeLayerDevice layer{};
    layer.n_experts = kExperts;
    layer.hidden_dim = kHidden;
    layer.inter_dim = kInter;
    layer.a8_block_size = 128;
    layer.fused_gate_up = true;
    layer.interleaved_gate_up = false;
    layer.shared_gu_rot_in = 128;
    layer.d_shared_gu_sign_in = d_gu_sin;
    layer.h_gate_up.resize(kExperts);
    layer.h_down.resize(kExperts);

    std::string err;
    for (uint32_t e = 0; e < kExperts; ++e) {
        const auto* gs = code_spec(kGuCodes[e]);
        const auto* ds = code_spec(kDnCodes[e]);
        const size_t gb = static_cast<size_t>((2u * kInter) / 16u) * (kHidden / 16u) * static_cast<size_t>(gs->W) * 4u;
        const size_t db = (kDnCodes[e] == FitqCode::Plain8)
                              ? (static_cast<size_t>(kHidden) * kInter)
                              : (static_cast<size_t>(kHidden / 16u) * (kInter / 16u) * static_cast<size_t>(ds->W) * 4u);
        gu_w[e].resize(gb);
        dn_w[e].resize(db);
        uint32_t s = 0x7700u + e * 91u;
        for (auto& b : gu_w[e]) b = static_cast<uint8_t>(xorshift32(s) & 0xFFu);
        for (auto& b : dn_w[e]) b = static_cast<uint8_t>(xorshift32(s) & 0xFFu);
        gu_sr[e] = rand_f32(2u * kInter, s ^ 1u, 0.1f);
        dn_sr[e] = rand_f32(kHidden, s ^ 2u, 0.1f);
        for (auto& v : gu_sr[e]) v = std::fabs(v) + 0.02f;
        for (auto& v : dn_sr[e]) v = std::fabs(v) + 0.02f;
        dn_sin[e] = rand_words(kInter / 32u, s ^ 3u);
        gu_sout[e] = rand_words((2u * kInter) / 32u, s ^ 4u);
        dn_sout[e] = rand_words(kHidden / 32u, s ^ 5u);

        FitqUploadMatrixDesc gu_u{};
        gu_u.code = kGuCodes[e];
        gu_u.src_order = TileOrder::InputMajor;
        gu_u.N = 2u * kInter;
        gu_u.K = kHidden;
        gu_u.rot_in = 128;
        gu_u.rot_out = 128;
        gu_u.a8_block_size = 128;
        gu_u.unit = 0.1f;
        gu_u.h_weights = gu_w[e].data();
        gu_u.weight_bytes = gu_w[e].size();
        gu_u.h_srow_fp32 = gu_sr[e].data();
        gu_u.d_sign_in_shared = d_gu_sin;
        gu_u.h_sign_out = gu_sout[e].data();

        void* d_gu = nullptr;
        const size_t gbytes = fitq_matrix_device_bytes(gu_u);
        CHECK(cudaMalloc(&d_gu, gbytes) == cudaSuccess, "malloc gu");
        allocs.push_back(d_gu);
        CHECK(fitq_upload_matrix(gu_u, d_gu, gbytes, layer.h_gate_up[e], stream, err), "upload gu");

        FitqUploadMatrixDesc dn_u{};
        dn_u.code = kDnCodes[e];
        dn_u.src_order = TileOrder::InputMajor;
        dn_u.N = kHidden;
        dn_u.K = kInter;
        dn_u.rot_in = 128;
        dn_u.rot_out = 128;
        dn_u.a8_block_size = 128;
        dn_u.unit = (kDnCodes[e] == FitqCode::Plain8) ? 1.0f : 0.1f;
        dn_u.h_weights = dn_w[e].data();
        dn_u.weight_bytes = dn_w[e].size();
        dn_u.h_srow_fp32 = dn_sr[e].data();
        dn_u.h_sign_in = dn_sin[e].data();
        dn_u.h_sign_out = dn_sout[e].data();

        void* d_dn = nullptr;
        const size_t dbytes = fitq_matrix_device_bytes(dn_u);
        CHECK(cudaMalloc(&d_dn, dbytes) == cudaSuccess, "malloc dn");
        allocs.push_back(d_dn);
        CHECK(fitq_upload_matrix(dn_u, d_dn, dbytes, layer.h_down[e], stream, err), "upload dn");

        auto fill_desc = [](const FitqDeviceMatrix& m, FitqDeviceExpertDesc& d) {
            const auto* sp = code_spec(m.code);
            d.code = static_cast<uint8_t>(m.code);
            d.needs_s8_bias = m.needs_s8_bias ? 1u : 0u;
            d.w_words = static_cast<uint16_t>(sp->W);
            d.rot_in = m.rot_in;
            d.rot_out = m.rot_out;
            d.unit = m.unit;
            d.centre = m.centre;
            d.d_weights = m.d_weights;
            d.d_srow = m.d_srow;
            d.d_sign_in = m.d_sign_in;
            d.d_sign_out = m.d_sign_out;
        };
        fill_desc(layer.h_gate_up[e], h_gu_desc[e]);
        fill_desc(layer.h_down[e], h_dn_desc[e]);
    }

    FitqDeviceExpertDesc* d_gu_arr = nullptr;
    FitqDeviceExpertDesc* d_dn_arr = nullptr;
    CHECK(cudaMalloc(&d_gu_arr, kExperts * sizeof(FitqDeviceExpertDesc)) == cudaSuccess, "malloc d_gu_arr");
    CHECK(cudaMalloc(&d_dn_arr, kExperts * sizeof(FitqDeviceExpertDesc)) == cudaSuccess, "malloc d_dn_arr");
    CHECK(cudaMemcpyAsync(d_gu_arr, h_gu_desc.data(), kExperts * sizeof(FitqDeviceExpertDesc),
                          cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy d_gu_arr");
    CHECK(cudaMemcpyAsync(d_dn_arr, h_dn_desc.data(), kExperts * sizeof(FitqDeviceExpertDesc),
                          cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy d_dn_arr");
    layer.d_gate_up = d_gu_arr;
    layer.d_down = d_dn_arr;

    // Test decode (M=1, 3, 9) AND Ampere INT8 Tensor Core prefill BM=64 (M=37, 64) & BM=128 (M=128) + accumulate=true
    for (uint32_t test_m : {1u, kM, 9u, 37u, 64u, 128u}) {
        auto h_x = rand_f32(test_m * kHidden, 0x9999u + test_m * 17u, 0.4f);
        std::vector<int32_t> h_ids(test_m * kTopK);
        std::vector<float> h_wts(test_m * kTopK);
        uint32_t s = 0x5151u + test_m * 31u;
        for (uint32_t m = 0; m < test_m; ++m) {
            const int32_t e0 = static_cast<int32_t>(xorshift32(s) % kExperts);
            const int32_t e1 = static_cast<int32_t>((e0 + 1 + (xorshift32(s) % (kExperts - 1))) % kExperts);
            h_ids[m * kTopK + 0] = e0;
            h_ids[m * kTopK + 1] = e1;
            const float w0 = 0.35f + 0.3f * static_cast<float>(xorshift32(s) & 255u) / 255.0f;
            h_wts[m * kTopK + 0] = w0;
            h_wts[m * kTopK + 1] = 1.0f - w0;
        }
        const bool do_acc = (test_m == 9u || test_m == 37u);
        auto h_seed = rand_f32(test_m * kHidden, 0xCAFEu + test_m, 0.2f);

        std::vector<float> cpu_y(test_m * kHidden, 0.0f);
        if (do_acc) cpu_y = h_seed;
        for (uint32_t m = 0; m < test_m; ++m) {
            for (uint32_t k = 0; k < kTopK; ++k) {
                const uint32_t eid = static_cast<uint32_t>(h_ids[m * kTopK + k]);
                const float wt = h_wts[m * kTopK + k];
                std::vector<float> mid(2u * kInter), act(kInter), out_e(kHidden);
                CHECK(linear_forward_ref_f32(
                          *code_spec(kGuCodes[eid]), gu_w[eid].data(), gu_sr[eid].data(),
                          0.1f, TileOrder::InputMajor, 1, 2u * kInter, kHidden, 128, h_gu_sin.data(),
                          128, gu_sout[eid].data(), 128, h_x.data() + m * kHidden, mid.data()),
                      "cpu moe gu");
                for (uint32_t i = 0; i < kInter; ++i) {
                    const float g = mid[i];
                    act[i] = (g / (1.0f + std::exp(-g))) * mid[kInter + i];
                }
                CHECK(linear_forward_ref_f32(
                          *code_spec(kDnCodes[eid]), dn_w[eid].data(), dn_sr[eid].data(),
                          (kDnCodes[eid] == FitqCode::Plain8) ? 1.0f : 0.1f, TileOrder::InputMajor,
                          1, kHidden, kInter, 128, dn_sin[eid].data(), 128, dn_sout[eid].data(), 128,
                          act.data(), out_e.data()),
                      "cpu moe down");
                for (uint32_t h = 0; h < kHidden; ++h) cpu_y[m * kHidden + h] += wt * out_e[h];
            }
        }

        float* d_x = nullptr;
        float* d_y = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "malloc x");
        CHECK(cudaMalloc(&d_y, cpu_y.size() * sizeof(float)) == cudaSuccess, "malloc y");
        CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "malloc ids");
        CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)) == cudaSuccess, "malloc wts");
        CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy x");
        if (do_acc) {
            CHECK(cudaMemcpyAsync(d_y, h_seed.data(), h_seed.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy seed");
        }
        CHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy ids");
        CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy wts");

        if (!fitq_moe_forward_f32(layer, ws, d_x, d_ids, d_wts, d_y, test_m, kTopK, do_acc, stream, err)) {
            std::fprintf(stderr, "FAIL fitq_moe_forward_f32(M=%u): %s\n", test_m, err.c_str());
            ++g_failures;
        }

        std::vector<float> gpu_y(cpu_y.size());
        CHECK(cudaMemcpyAsync(gpu_y.data(), d_y, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "copy y");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync moe");

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "mixed-code MoE parity (M=%u, acc=%d)", test_m, do_acc ? 1 : 0);
        check_parity_f32(cpu_y.data(), gpu_y.data(), cpu_y.size(), 2e-3, 5e-4, lbl);

        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_ids);
        cudaFree(d_wts);
    }
    cudaFree(d_gu_arr);
    cudaFree(d_dn_arr);
    cudaFree(d_gu_sin);
    for (void* p : allocs) cudaFree(p);
}

void test_sc0_interleaved_moe_parity(FitqWorkspace& ws, cudaStream_t stream) {
    // Exercises fast SC0 decode (M=1,2,4,8), multi-stream CMODE prefill (M=64,100), interleaved gate_up,
    // fused gated shared expert, and whole-token A8 prefill (a8_block_size=0).
    constexpr uint32_t kExperts = 8;
    constexpr uint32_t kTopK = 4;
    constexpr uint32_t kHidden = 256;
    static constexpr FitqCode kSc0Codes[kExperts] = {
        FitqCode::Fq3p5, FitqCode::Fq4, FitqCode::Fq3, FitqCode::Fq2p5,
        FitqCode::Fq4p5, FitqCode::Fq3p5, FitqCode::Fq4, FitqCode::Fq3
    };
    static constexpr FitqCode kMixedSplitCodes[kExperts] = {
        FitqCode::Fq3p5, FitqCode::Fq4, FitqCode::Fq3, FitqCode::Fq2p5,
        FitqCode::Fq4p5, FitqCode::Fq6, FitqCode::Fq5, FitqCode::Fq3p5
    };

    auto run_suite = [&](const FitqCode* codes, uint32_t kInter, uint32_t a8_blk, bool interleaved, bool test_shared) {
        uint32_t seed = 0x2468Au + a8_blk * 13u + (interleaved ? 7u : 0u);
        auto h_gu_sin = rand_words(kHidden / 32u, seed ^ 0x1111u);
        uint32_t* d_gu_sin = nullptr;
        CHECK(cudaMalloc(&d_gu_sin, h_gu_sin.size() * 4u) == cudaSuccess, "malloc sc0 gu_sin");
        CHECK(cudaMemcpyAsync(d_gu_sin, h_gu_sin.data(), h_gu_sin.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess,
              "copy sc0 gu_sin");

        FitqMoeLayerDevice layer{};
        layer.n_experts = kExperts;
        layer.hidden_dim = kHidden;
        layer.inter_dim = kInter;
        layer.a8_block_size = a8_blk;
        layer.fused_gate_up = true;
        layer.interleaved_gate_up = interleaved;
        layer.shared_gu_rot_in = 128;
        layer.d_shared_gu_sign_in = d_gu_sin;
        layer.h_gate_up.resize(kExperts);
        layer.h_down.resize(kExperts);

        std::vector<void*> allocs;
        std::vector<std::vector<uint8_t>> gu_w(kExperts), dn_w(kExperts);
        std::vector<std::vector<float>> gu_sr(kExperts), dn_sr(kExperts);
        std::vector<std::vector<uint32_t>> gu_sout(kExperts), dn_sin(kExperts), dn_sout(kExperts);
        std::vector<FitqDeviceExpertDesc> h_dgu(kExperts), h_ddn(kExperts);
        std::string err;

        for (uint32_t e = 0; e < kExperts; ++e) {
            const FitqCodeSpec* sp = code_spec(codes[e]);
            auto build = [&](uint32_t N, uint32_t K, std::vector<uint8_t>& w, std::vector<float>& sr,
                             std::vector<uint32_t>& sin, std::vector<uint32_t>& sout, const uint32_t* shared_sin,
                             FitqDeviceMatrix& dm, FitqDeviceExpertDesc& desc) {
                w.resize((N / 16u) * (K / 16u) * static_cast<size_t>(sp->W) * 4u);
                for (auto& b : w) b = static_cast<uint8_t>(xorshift32(seed) & 0xFFu);
                sr.resize(N);
                for (auto& v : sr) v = 0.05f + 0.1f * (static_cast<float>(xorshift32(seed) & 255u) / 255.0f);
                sin = rand_words(K / 32u, xorshift32(seed));
                sout = rand_words(N / 32u, xorshift32(seed));
                FitqUploadMatrixDesc ud{};
                ud.code = codes[e];
                ud.src_order = TileOrder::InputMajor;
                ud.N = N; ud.K = K; ud.rot_in = 128; ud.rot_out = 128; ud.a8_block_size = a8_blk; ud.unit = 0.125f;
                ud.h_weights = w.data(); ud.weight_bytes = w.size(); ud.h_srow_fp32 = sr.data();
                ud.h_sign_in = shared_sin ? nullptr : sin.data();
                ud.d_sign_in_shared = shared_sin;
                ud.h_sign_out = sout.data();
                const size_t nb = fitq_matrix_device_bytes(ud);
                void* buf = nullptr;
                CHECK(cudaMalloc(&buf, nb) == cudaSuccess, "malloc sc0 mat");
                allocs.push_back(buf);
                CHECK(fitq_upload_matrix(ud, buf, nb, dm, stream, err), "upload sc0 mat");
                desc.code = static_cast<uint8_t>(dm.code);
                desc.needs_s8_bias = dm.needs_s8_bias ? 1u : 0u;
                desc.w_words = static_cast<uint16_t>(sp->W);
                desc.rot_in = dm.rot_in; desc.rot_out = dm.rot_out;
                desc.unit = dm.unit; desc.centre = dm.centre;
                desc.d_weights = dm.d_weights; desc.d_srow = dm.d_srow;
                desc.d_sign_in = dm.d_sign_in; desc.d_sign_out = dm.d_sign_out;
            };
            build(2u * kInter, kHidden, gu_w[e], gu_sr[e], dn_sin[e], gu_sout[e], d_gu_sin, layer.h_gate_up[e], h_dgu[e]);
            build(kHidden, kInter, dn_w[e], dn_sr[e], dn_sin[e], dn_sout[e], nullptr, layer.h_down[e], h_ddn[e]);
        }
        FitqDeviceExpertDesc *dgu = nullptr, *ddn = nullptr;
        CHECK(cudaMalloc(&dgu, kExperts * sizeof(FitqDeviceExpertDesc)) == cudaSuccess, "malloc sc0 dgu");
        CHECK(cudaMalloc(&ddn, kExperts * sizeof(FitqDeviceExpertDesc)) == cudaSuccess, "malloc sc0 ddn");
        CHECK(cudaMemcpyAsync(dgu, h_dgu.data(), kExperts * sizeof(FitqDeviceExpertDesc), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy sc0 dgu");
        CHECK(cudaMemcpyAsync(ddn, h_ddn.data(), kExperts * sizeof(FitqDeviceExpertDesc), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy sc0 ddn");
        layer.d_gate_up = dgu;
        layer.d_down = ddn;

        for (uint32_t M : {1u, 2u, 4u, 8u, 64u, 100u}) {
            auto hx = rand_f32(M * kHidden, seed ^ (M * 19u), 0.4f);
            auto hsh = rand_f32(M * kHidden, seed ^ (M * 23u), 0.3f);
            auto hsg = rand_f32(M, seed ^ (M * 29u), 1.5f);
            std::vector<int32_t> hids(M * kTopK);
            std::vector<float> hw(M * kTopK, 0.25f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < kTopK; ++k) hids[m * kTopK + k] = static_cast<int32_t>((m + k * 2u) % kExperts);
            }
            std::vector<float> cpu_y(M * kHidden, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                if (test_shared) {
                    const float g = 1.0f / (1.0f + std::exp(-hsg[m]));
                    for (uint32_t j = 0; j < kHidden; ++j) cpu_y[m * kHidden + j] = hsh[m * kHidden + j] * g;
                }
                for (uint32_t k = 0; k < kTopK; ++k) {
                    const uint32_t e = static_cast<uint32_t>(hids[m * kTopK + k]);
                    const FitqCodeSpec* sp = code_spec(codes[e]);
                    std::vector<float> mid(2u * kInter), act(kInter), out_e(kHidden);
                    CHECK(linear_forward_ref_f32(*sp, gu_w[e].data(), gu_sr[e].data(), 0.125f, TileOrder::InputMajor,
                                                 1, 2u * kInter, kHidden, 128, h_gu_sin.data(), 128, gu_sout[e].data(), a8_blk,
                                                 hx.data() + m * kHidden, mid.data()), "cpu sc0 gu");
                    for (uint32_t i = 0; i < kInter; ++i) {
                        const float gv = interleaved ? mid[2u * i] : mid[i];
                        const float uv = interleaved ? mid[2u * i + 1u] : mid[kInter + i];
                        act[i] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                    CHECK(linear_forward_ref_f32(*sp, dn_w[e].data(), dn_sr[e].data(), 0.125f, TileOrder::InputMajor,
                                                 1, kHidden, kInter, 128, dn_sin[e].data(), 128, dn_sout[e].data(), a8_blk,
                                                 act.data(), out_e.data()), "cpu sc0 dn");
                    for (uint32_t j = 0; j < kHidden; ++j) cpu_y[m * kHidden + j] += hw[m * kTopK + k] * out_e[j];
                }
            }
            float *dx = nullptr, *dy = nullptr, *dw = nullptr, *dsh = nullptr, *dsg = nullptr;
            int32_t* dids = nullptr;
            CHECK(cudaMalloc(&dx, hx.size() * 4u) == cudaSuccess, "malloc dx");
            CHECK(cudaMalloc(&dy, cpu_y.size() * 4u) == cudaSuccess, "malloc dy");
            CHECK(cudaMalloc(&dw, hw.size() * 4u) == cudaSuccess, "malloc dw");
            CHECK(cudaMalloc(&dids, hids.size() * 4u) == cudaSuccess, "malloc dids");
            CHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy dx");
            CHECK(cudaMemcpyAsync(dw, hw.data(), hw.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy dw");
            CHECK(cudaMemcpyAsync(dids, hids.data(), hids.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy dids");
            if (test_shared) {
                CHECK(cudaMalloc(&dsh, hsh.size() * 4u) == cudaSuccess, "malloc dsh");
                CHECK(cudaMalloc(&dsg, hsg.size() * 4u) == cudaSuccess, "malloc dsg");
                CHECK(cudaMemcpyAsync(dsh, hsh.data(), hsh.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy dsh");
                CHECK(cudaMemcpyAsync(dsg, hsg.data(), hsg.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy dsg");
            }
            if (!fitq_moe_forward_f32(layer, ws, dx, dids, dw, dy, M, kTopK, false, stream, err, dsh, dsg)) {
                std::fprintf(stderr, "FAIL sc0 MoE(a8=%u, M=%u): %s\n", a8_blk, M, err.c_str());
                ++g_failures;
            }
            std::vector<float> gpu_y(cpu_y.size());
            CHECK(cudaMemcpyAsync(gpu_y.data(), dy, gpu_y.size() * 4u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "copy dy");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync sc0 moe");
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "sc0 MoE parity (I=%u, a8=%u, M=%u)", kInter, a8_blk, M);
            check_parity_f32(cpu_y.data(), gpu_y.data(), cpu_y.size(), 5e-3, 1e-3, lbl);

            // Bitwise determinism check on zero-atomic paths (decode M<=16 and block-128 FP16-staged prefill M>16).
            if (M <= 16u || a8_blk == 128u) {
                CHECK(cudaMemsetAsync(dy, 0, gpu_y.size() * 4u, stream) == cudaSuccess, "zero dy det");
                CHECK(fitq_moe_forward_f32(layer, ws, dx, dids, dw, dy, M, kTopK, false, stream, err, dsh, dsg),
                      "sc0 MoE det repeat");
                std::vector<float> gpu_y2(cpu_y.size());
                CHECK(cudaMemcpyAsync(gpu_y2.data(), dy, gpu_y2.size() * 4u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "copy dy2");
                CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync sc0 moe det");
                CHECK(std::memcmp(gpu_y.data(), gpu_y2.data(), gpu_y.size() * sizeof(float)) == 0,
                      "sc0 MoE bitwise determinism across repeated runs");
            }
            cudaFree(dx); cudaFree(dy); cudaFree(dw); cudaFree(dids);
            if (dsh) cudaFree(dsh);
            if (dsg) cudaFree(dsg);
        }
        cudaFree(dgu); cudaFree(ddn); cudaFree(d_gu_sin);
        for (void* p : allocs) cudaFree(p);
    };

    run_suite(kSc0Codes, 128u, 128u, true, true);
    run_suite(kMixedSplitCodes, 512u, 128u, true, true);
    run_suite(kSc0Codes, 128u, 0u, false, true);
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void test_dense_prefill_tc_f16_bf16_parity(FitqWorkspace& ws, cudaStream_t stream) {
    static constexpr FitqCode kCodes[] = {
        FitqCode::Fq5, FitqCode::Fq5p5, FitqCode::Fq6, FitqCode::Plain8,
    };
    const uint32_t N = 256u, K = 256u;
    const uint32_t ldx = K + 16u, ldy = N + 16u;

    for (FitqCode code : kCodes) {
        const uint32_t a8_blk = 128u;
        const TileOrder order = TileOrder::InputMajor;

        for (uint32_t rot_out : {128u, 1u}) {
            uint32_t rng = 0xD35E0001u ^ (static_cast<uint32_t>(code) * 31u) ^ rot_out;
            const FitqCodeSpec* spec = code_spec(code);
            CHECK(spec != nullptr, "dense tc code_spec");
            if (!spec) continue;

            std::vector<uint32_t> h_streams;
            std::vector<uint8_t> h_u8;
            if (code == FitqCode::Plain8) {
                h_u8.resize(static_cast<size_t>(N) * K);
                for (auto& b : h_u8) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            } else {
                const size_t ntiles = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 4);
                h_streams.resize(ntiles * static_cast<size_t>(spec->W));
                for (auto& w : h_streams) w = xorshift32(rng);
            }

            std::vector<float> h_srow_f32(N);
            for (uint32_t r = 0; r < N; ++r) {
                h_srow_f32[r] = 0.02f + 0.08f * static_cast<float>(xorshift32(rng) & 1023u) / 1023.0f;
            }
            auto h_sin = rand_words(K >> 5, rng ^ 0x1111u);
            auto h_sout = rand_words(N >> 5, rng ^ 0x2222u);

            const float unit = (code == FitqCode::Plain8) ? 1.0f : 0.25f;
            FitqUploadMatrixDesc desc{};
            desc.code = code; desc.src_order = order;
            desc.N = N; desc.K = K; desc.rot_in = 128u; desc.rot_out = rot_out;
            desc.a8_block_size = a8_blk; desc.unit = unit;
            desc.h_weights = (code == FitqCode::Plain8) ? static_cast<const void*>(h_u8.data())
                                                        : static_cast<const void*>(h_streams.data());
            desc.weight_bytes = (code == FitqCode::Plain8) ? h_u8.size() : h_streams.size() * 4u;
            desc.h_srow_fp32 = h_srow_f32.data();
            desc.h_sign_in = h_sin.data();
            desc.h_sign_out = (rot_out > 1u) ? h_sout.data() : nullptr;

            const size_t dbytes = fitq_matrix_device_bytes(desc);
            void* d_buf = nullptr;
            CHECK(cudaMalloc(&d_buf, dbytes) == cudaSuccess, "dense tc malloc");
            FitqDeviceMatrix dmat{};
            std::string err;
            CHECK(fitq_upload_matrix(desc, d_buf, dbytes, dmat, stream, err), ("dense tc upload: " + err).c_str());

            // Decode rotated W_tilde on CPU for reference
            std::vector<float> w_tilde(static_cast<size_t>(N) * K);
            if (code == FitqCode::Plain8) {
                CHECK(decode_plain8_matrix_rotated_f32(h_u8.data(), desc.h_srow_fp32, N, K, w_tilde.data()), "p8 ref");
            } else {
                CHECK(decode_packed_matrix_rotated_f32(*spec, h_streams.data(), desc.h_srow_fp32,
                                                       unit, order, N, K, w_tilde.data()), "packed ref");
            }

            for (uint32_t M : {64u, 100u}) {
                for (int is_bf16 : {0, 1}) {
                    std::vector<uint16_t> h_x16(static_cast<size_t>(M) * ldx, 0u);
                    std::vector<float> h_xf(static_cast<size_t>(M) * K, 0.0f);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t c = 0; c < K; ++c) {
                            const float raw = (static_cast<float>(static_cast<int>(xorshift32(rng) & 2047u) - 1024)) / 512.0f;
                            if (is_bf16) {
                                const uint16_t b = f32_to_bf16_bits(raw);
                                h_x16[static_cast<size_t>(m) * ldx + c] = b;
                                h_xf[static_cast<size_t>(m) * K + c] = bf16_bits_to_f32(b);
                            } else {
                                const uint16_t h = f32_to_f16(raw);
                                h_x16[static_cast<size_t>(m) * ldx + c] = h;
                                h_xf[static_cast<size_t>(m) * K + c] = f16_to_f32(h);
                            }
                        }
                    }

                    // Reference via fitq_linear_forward_f32 (or CPU rotated A8 matmul)
                    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
                    const uint32_t eff_blk = static_cast<uint32_t>(effective_a8_block_size(K, a8_blk));
                    for (uint32_t m = 0; m < M; ++m) {
                        std::vector<float> xr(K);
                        fwht_blocks_f32(h_xf.data() + static_cast<size_t>(m) * K, xr.data(), K, 128u, h_sin.data(), true);
                        std::vector<float> xdq(K);
                        for (uint32_t b = 0; b < K / eff_blk; ++b) {
                            float amax = 0.0f;
                            for (uint32_t i = 0; i < eff_blk; ++i) amax = std::max(amax, std::fabs(xr[b * eff_blk + i]));
                            if (amax < 1e-8f) amax = 1e-8f;
                            const float sc = amax / 127.0f;
                            const float inv = 127.0f / amax;
                            for (uint32_t i = 0; i < eff_blk; ++i) {
                                float q = std::nearbyint(xr[b * eff_blk + i] * inv);
                                q = std::max(-127.0f, std::min(127.0f, q));
                                xdq[b * eff_blk + i] = q * sc;
                            }
                        }
                        std::vector<float> yr(N, 0.0f);
                        for (uint32_t r = 0; r < N; ++r) {
                            double acc = 0.0;
                            for (uint32_t c = 0; c < K; ++c) acc += static_cast<double>(w_tilde[static_cast<size_t>(r) * K + c]) * xdq[c];
                            yr[r] = static_cast<float>(acc);
                        }
                        if (rot_out > 1u) {
                            fwht_blocks_f32(yr.data(), y_ref.data() + static_cast<size_t>(m) * N, N, rot_out, h_sout.data(), false);
                        } else {
                            std::memcpy(y_ref.data() + static_cast<size_t>(m) * N, yr.data(), N * 4u);
                        }
                    }

                    uint16_t* d_x16 = nullptr;
                    float* d_y = nullptr;
                    const uint32_t use_ldy = ldy;
                    CHECK(cudaMalloc(&d_x16, h_x16.size() * 2u) == cudaSuccess, "d_x16 malloc");
                    CHECK(cudaMalloc(&d_y, static_cast<size_t>(M) * use_ldy * 4u) == cudaSuccess, "d_y malloc");
                    CHECK(cudaMemcpyAsync(d_x16, h_x16.data(), h_x16.size() * 2u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "d_x16 h2d");
                    CHECK(cudaMemsetAsync(d_y, 0, static_cast<size_t>(M) * use_ldy * 4u, stream) == cudaSuccess, "d_y zero");
                    CHECK(fitq_linear_forward_f16_to_f32(dmat, ws, d_x16, d_y, M, ldx, use_ldy, is_bf16 != 0, false, stream, err),
                          ("fitq_linear_forward_f16_to_f32: " + err).c_str());
                    std::vector<float> y_gpu(static_cast<size_t>(M) * use_ldy);
                    CHECK(cudaMemcpyAsync(y_gpu.data(), d_y, y_gpu.size() * 4u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d_y d2h");
                    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "dense tc sync");

                    std::vector<float> y_gpu_compact(static_cast<size_t>(M) * N);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy(y_gpu_compact.data() + static_cast<size_t>(m) * N,
                                    y_gpu.data() + static_cast<size_t>(m) * use_ldy,
                                    N * sizeof(float));
                    }
                    char lbl[160];
                    std::snprintf(lbl, sizeof(lbl), "dense_prefill_tc code=%u rot_out=%u M=%u bf16=%d",
                                  static_cast<unsigned>(code), rot_out, M, is_bf16);
                    check_parity_f32(y_ref.data(), y_gpu_compact.data(), y_ref.size(), 2e-3, 5e-3, lbl);
                    cudaFree(d_x16);
                    cudaFree(d_y);
                }
            }
            cudaFree(d_buf);
        }
    }
}

void test_linear_accumulate_regression(FitqWorkspace& ws, cudaStream_t stream) {
    // Regression for accumulate=true with rot_out=128 and a8_blk=64 (non-TC cuBLAS prefill fallback)
    // as well as decode (M=1, M=4) and TC prefill (M=64, a8_blk=128).
    for (uint32_t a8_blk : {64u, 128u}) {
        for (uint32_t rot_out : {128u, 1u}) {
            const FitqCode code = FitqCode::Fq2;
            const FitqCodeSpec* spec = code_spec(code);
            CHECK(spec != nullptr, "acc reg code_spec");
            if (!spec) return;

            const uint32_t N = 128u, K = 256u, rot_in = 128u;
            const size_t w_bytes = static_cast<size_t>(N / 16u) * (K / 16u) * static_cast<size_t>(spec->W) * 4u;
            std::vector<uint8_t> h_w(w_bytes);
            uint32_t seed = 0xACC0001u ^ a8_blk ^ (rot_out << 8);
            for (auto& b : h_w) b = static_cast<uint8_t>(xorshift32(seed) & 0xFFu);
            std::vector<float> h_srow(N, 0.1f);
            auto h_sin = rand_words(K / 32u, seed ^ 1u);
            auto h_sout = rand_words(N / 32u, seed ^ 2u);

            FitqUploadMatrixDesc ud{};
            ud.code = code; ud.src_order = TileOrder::InputMajor;
            ud.N = N; ud.K = K; ud.rot_in = rot_in; ud.rot_out = rot_out;
            ud.a8_block_size = a8_blk; ud.unit = 0.125f;
            ud.h_weights = h_w.data(); ud.weight_bytes = h_w.size();
            ud.h_srow_fp32 = h_srow.data();
            ud.h_sign_in = h_sin.data();
            ud.h_sign_out = (rot_out > 1u) ? h_sout.data() : nullptr;

            const size_t dev_bytes = fitq_matrix_device_bytes(ud);
            void* d_buf = nullptr;
            CHECK(cudaMalloc(&d_buf, dev_bytes) == cudaSuccess, "acc reg malloc mat");
            FitqDeviceMatrix dmat{};
            std::string err;
            CHECK(fitq_upload_matrix(ud, d_buf, dev_bytes, dmat, stream, err), "acc reg upload");

            for (uint32_t M : {1u, 4u, 8u, 64u}) {
                // Case A: zero input, pre-populated 1.0 output -> must remain exactly 1.0 (never unrotated in-place!)
                {
                    std::vector<float> h_x(static_cast<size_t>(M) * K, 0.0f);
                    std::vector<float> h_y_init(static_cast<size_t>(M) * N, 1.0f);
                    float *d_x = nullptr, *d_y = nullptr;
                    CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "acc zero d_x");
                    CHECK(cudaMalloc(&d_y, h_y_init.size() * sizeof(float)) == cudaSuccess, "acc zero d_y");
                    CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "acc zero copy x");
                    CHECK(cudaMemcpyAsync(d_y, h_y_init.data(), h_y_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "acc zero copy y");
                    CHECK(fitq_linear_forward_f32(dmat, ws, d_x, d_y, M, false, true, stream, err), "acc zero forward");
                    std::vector<float> gpu_y(h_y_init.size());
                    CHECK(cudaMemcpyAsync(gpu_y.data(), d_y, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "acc zero d2h");
                    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "acc zero sync");
                    cudaFree(d_x);
                    cudaFree(d_y);
                    char lbl[160];
                    std::snprintf(lbl, sizeof(lbl), "linear accumulate zero-in M=%u a8=%u rot_out=%u", M, a8_blk, rot_out);
                    check_parity_f32(h_y_init.data(), gpu_y.data(), h_y_init.size(), 0.0, 1e-5, lbl);
                }

                // Case B: non-zero input + non-uniform pre-populated output -> must equal init + linear_forward_ref_f32
                {
                    auto h_x = rand_f32(static_cast<size_t>(M) * K, seed ^ (M * 17u));
                    auto h_init = rand_f32(static_cast<size_t>(M) * N, seed ^ (M * 29u), 1.5f);
                    std::vector<float> cpu_y(static_cast<size_t>(M) * N);
                    CHECK(linear_forward_ref_f32(*spec, h_w.data(), h_srow.data(), ud.unit, TileOrder::InputMajor,
                                                 M, N, K, rot_in, h_sin.data(), rot_out, ud.h_sign_out, a8_blk,
                                                 h_x.data(), cpu_y.data()),
                          "acc non-zero cpu ref");
                    for (size_t i = 0; i < cpu_y.size(); ++i) cpu_y[i] += h_init[i];

                    float *d_x = nullptr, *d_y = nullptr;
                    CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "acc nz d_x");
                    CHECK(cudaMalloc(&d_y, h_init.size() * sizeof(float)) == cudaSuccess, "acc nz d_y");
                    CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "acc nz copy x");
                    CHECK(cudaMemcpyAsync(d_y, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "acc nz copy y");
                    CHECK(fitq_linear_forward_f32(dmat, ws, d_x, d_y, M, false, true, stream, err), "acc nz forward");
                    std::vector<float> gpu_y(cpu_y.size());
                    CHECK(cudaMemcpyAsync(gpu_y.data(), d_y, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "acc nz d2h");
                    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "acc nz sync");
                    cudaFree(d_x);
                    cudaFree(d_y);
                    char lbl[160];
                    std::snprintf(lbl, sizeof(lbl), "linear accumulate non-zero M=%u a8=%u rot_out=%u", M, a8_blk, rot_out);
                    check_parity_f32(cpu_y.data(), gpu_y.data(), cpu_y.size(), 1e-3, 5e-4, lbl);
                }
            }
            cudaFree(d_buf);
        }
    }
}

void bench_dense_decode_m1(FitqWorkspace& ws, cudaStream_t stream) {
    const uint32_t N = 3072u, K = 12288u, M = 1u;
    const FitqCode kBenchCodes[] = {
        FitqCode::Fq2, FitqCode::Fq3, FitqCode::Fq3p5, FitqCode::Fq4,
        FitqCode::Fq5, FitqCode::Fq5p5, FitqCode::Fq6,
    };
    auto h_x = rand_f32(K, 0xBEEF0001u, 0.5f);
    float* d_x = nullptr;
    float* d_y = nullptr;
    CHECK(cudaMalloc(&d_x, K * sizeof(float)) == cudaSuccess, "bench d_x");
    CHECK(cudaMalloc(&d_y, N * sizeof(float)) == cudaSuccess, "bench d_y");
    CHECK(cudaMemcpyAsync(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "bench copy x");
    std::vector<float> h_srow(N, 0.05f);
    auto h_sin = rand_words(K / 32u, 0xBEEF0002u);

    std::printf("Dense M=1 prequantized decode benchmark (N=%u, K=%u, rot_in=128, rot_out=1, a8_blk=128):\n", N, K);
    for (FitqCode code : kBenchCodes) {
        const FitqCodeSpec* spec = code_spec(code);
        const size_t w_bytes = static_cast<size_t>(N / 16u) * (K / 16u) * static_cast<size_t>(spec->W) * 4u;
        std::vector<uint8_t> h_w(w_bytes);
        uint32_t s = 0x10000u + static_cast<uint32_t>(code) * 97u;
        for (size_t i = 0; i < w_bytes; ++i) h_w[i] = static_cast<uint8_t>(xorshift32(s) & 0xFFu);

        FitqUploadMatrixDesc ud{};
        ud.code = code; ud.src_order = TileOrder::OutputMajor;
        ud.N = N; ud.K = K; ud.rot_in = 128u; ud.rot_out = 1u;
        ud.a8_block_size = 128u; ud.unit = 0.125f;
        ud.h_weights = h_w.data(); ud.weight_bytes = h_w.size();
        ud.h_srow_fp32 = h_srow.data(); ud.h_sign_in = h_sin.data();

        const size_t dbytes = fitq_matrix_device_bytes(ud);
        void* d_buf = nullptr;
        CHECK(cudaMalloc(&d_buf, dbytes) == cudaSuccess, "bench mat malloc");
        FitqDeviceMatrix dmat{};
        std::string err;
        CHECK(fitq_upload_matrix(ud, d_buf, dbytes, dmat, stream, err), "bench mat upload");

        // Pre-quantize input once + verify parity against CPU reference on first run
        CHECK(fitq_linear_forward_f32(dmat, ws, d_x, d_y, M, false, false, stream, err), "bench prequant");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "bench sync 0");

        if (code == FitqCode::Fq2 || code == FitqCode::Fq4 ||
            code == FitqCode::Fq5 || code == FitqCode::Fq5p5 || code == FitqCode::Fq6) {
            std::vector<float> cpu_y(N);
            CHECK(linear_forward_ref_f32(*spec, h_w.data(), h_srow.data(), ud.unit, TileOrder::OutputMajor,
                                         M, N, K, 128u, h_sin.data(), 1u, nullptr, 128u, h_x.data(), cpu_y.data()),
                  "bench large parity cpu");
            std::vector<float> gpu_y(N);
            CHECK(cudaMemcpy(gpu_y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "bench d2h");
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "large M=1 parity %s (N=%u K=%u)", spec->name, N, K);
            check_parity_f32(cpu_y.data(), gpu_y.data(), N, 1e-3, 1e-3, lbl);
        }

        // Warmup + timed prequantized runs
        for (int i = 0; i < 20; ++i) {
            CHECK(fitq_linear_forward_f32(dmat, ws, nullptr, d_y, M, true, false, stream, err), "bench warm");
        }
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        constexpr int kIters = 200;
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < kIters; ++i) {
            fitq_linear_forward_f32(dmat, ws, nullptr, d_y, M, true, false, stream, err);
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        const double us = (static_cast<double>(ms) * 1000.0) / kIters;
        const double gbps = (static_cast<double>(w_bytes) / 1e9) / (us * 1e-6);
        std::printf("  %-6s : %6.2f us  (%.1f GB/s effective over %.2f MB)\n",
                    spec->name, us, gbps, static_cast<double>(w_bytes) / 1e6);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_buf);
    }
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_output_mask_and_f16_io_parity(FitqWorkspace& ws, cudaStream_t stream) {
    const uint32_t N = 256u, K = 256u;
    const uint32_t ldx = K + 16u, ldy = N + 16u;
    static constexpr FitqCode kCodes[] = {FitqCode::Fq4, FitqCode::Fq5, FitqCode::Fq5p5, FitqCode::Fq6};

    for (FitqCode code : kCodes) {
        const FitqCodeSpec* spec = code_spec(code);
        CHECK(spec != nullptr, "mask/f16 code_spec");
        if (!spec) continue;

        const std::vector<uint32_t> rot_ins =
            (code == FitqCode::Fq4) ? std::vector<uint32_t>{128u, 1u} : std::vector<uint32_t>{128u};
        for (uint32_t rot_in : rot_ins) {
            for (uint32_t rot_out : {128u, 1u}) {
                uint32_t seed = 0x4A5B0001u ^ (static_cast<uint32_t>(code) * 131u) ^ (rot_in << 4) ^ rot_out;
            const size_t w_bytes = static_cast<size_t>(N / 16u) * (K / 16u) * static_cast<size_t>(spec->W) * 4u;
            std::vector<uint8_t> h_w(w_bytes);
            for (auto& b : h_w) b = static_cast<uint8_t>(xorshift32(seed) & 0xFFu);
            std::vector<float> h_srow(N);
            for (uint32_t r = 0; r < N; ++r) {
                h_srow[r] = 0.04f + 0.08f * static_cast<float>(xorshift32(seed) & 255u) / 255.0f;
            }
            auto h_sin = rand_words(K / 32u, seed ^ 0x1111u);
            auto h_sout = rand_words(N / 32u, seed ^ 0x2222u);
            std::vector<uint32_t> h_mask(N / 32u, 0u);
            for (uint32_t r = 0; r < N; ++r) {
                if ((r % 3u) != 0u && (r % 11u) != 0u) h_mask[r >> 5] |= (1u << (r & 31u));
            }
            const float unit = 0.125f;

            FitqUploadMatrixDesc ud{};
            ud.code = code; ud.src_order = TileOrder::InputMajor;
            ud.N = N; ud.K = K; ud.rot_in = rot_in; ud.rot_out = rot_out;
            ud.a8_block_size = 128u; ud.unit = unit;
            ud.h_weights = h_w.data(); ud.weight_bytes = h_w.size();
            ud.h_srow_fp32 = h_srow.data();
            ud.h_sign_in = (rot_in > 1u) ? h_sin.data() : nullptr;
            ud.h_sign_out = (rot_out > 1u) ? h_sout.data() : nullptr;
            ud.h_output_mask = h_mask.data();

            const size_t dbytes = fitq_matrix_device_bytes(ud);
            void* d_buf = nullptr;
            CHECK(cudaMalloc(&d_buf, dbytes) == cudaSuccess, "mask malloc mat");
            FitqDeviceMatrix dmat{};
            std::string err;
            CHECK(fitq_upload_matrix(ud, d_buf, dbytes, dmat, stream, err), ("mask upload: " + err).c_str());
            CHECK(dmat.d_output_mask != nullptr, "dmat.d_output_mask populated");

            // 1. Dequantization with output_mask
            {
                std::vector<float> cpu_rot(static_cast<size_t>(N) * K), cpu_w(static_cast<size_t>(N) * K);
                CHECK(decode_packed_matrix_rotated_f32(*spec, reinterpret_cast<const uint32_t*>(h_w.data()),
                                                       h_srow.data(), unit, TileOrder::InputMajor, N, K, cpu_rot.data()),
                      "mask deq cpu rot");
                CHECK(unrotate_matrix_f32(cpu_rot.data(), N, K, rot_in, ud.h_sign_in, rot_out, ud.h_sign_out, cpu_w.data()),
                      "mask deq cpu unrot");
                for (uint32_t r = 0; r < N; ++r) {
                    if (((h_mask[r >> 5] >> (r & 31u)) & 1u) == 0u) {
                        std::fill(cpu_w.begin() + static_cast<size_t>(r) * K,
                                  cpu_w.begin() + static_cast<size_t>(r + 1u) * K, 0.0f);
                    }
                }
                float* d_deq = nullptr;
                CHECK(cudaMalloc(&d_deq, cpu_w.size() * sizeof(float)) == cudaSuccess, "mask malloc deq");
                CHECK(fitq_dequant_matrix_f32(dmat, d_deq, stream, err), "mask fitq_dequant_matrix_f32");
                std::vector<float> gpu_w(cpu_w.size());
                CHECK(cudaMemcpyAsync(gpu_w.data(), d_deq, cpu_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                      "mask deq d2h");
                CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "mask deq sync");
                cudaFree(d_deq);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "mask dequant (rot_in=%u rot_out=%u)", rot_in, rot_out);
                check_parity_f32(cpu_w.data(), gpu_w.data(), cpu_w.size(), 0.0, 2e-4, lbl);
                for (uint32_t r = 0; r < N; ++r) {
                    if (((h_mask[r >> 5] >> (r & 31u)) & 1u) == 0u) {
                        for (uint32_t c = 0; c < K; ++c) CHECK(gpu_w[static_cast<size_t>(r) * K + c] == 0.0f, "masked deq row strictly zero");
                    }
                }
            }

            // 2. FP32 linear (M={1,4,64}, accumulate={false,true}) with output_mask
            for (uint32_t M : {1u, 4u, 8u, 64u}) {
                for (bool acc : {false, true}) {
                    auto h_x = rand_f32(static_cast<size_t>(M) * K, seed ^ (M * 17u) ^ (acc ? 3u : 0u));
                    auto h_init = rand_f32(static_cast<size_t>(M) * N, seed ^ (M * 29u) ^ 7u, 0.8f);
                    std::vector<float> cpu_y(static_cast<size_t>(M) * N);
                    CHECK(linear_forward_ref_f32(*spec, h_w.data(), h_srow.data(), unit, TileOrder::InputMajor,
                                                 M, N, K, rot_in, ud.h_sign_in, rot_out, ud.h_sign_out, 128u,
                                                 h_x.data(), cpu_y.data(), h_mask.data()),
                          "mask linear cpu ref");
                    if (acc) {
                        for (size_t i = 0; i < cpu_y.size(); ++i) cpu_y[i] += h_init[i];
                    }
                    float *d_x = nullptr, *d_y = nullptr;
                    CHECK(cudaMalloc(&d_x, h_x.size() * 4u) == cudaSuccess, "mask lin d_x");
                    CHECK(cudaMalloc(&d_y, cpu_y.size() * 4u) == cudaSuccess, "mask lin d_y");
                    CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "mask lin copy x");
                    if (acc) {
                        CHECK(cudaMemcpyAsync(d_y, h_init.data(), h_init.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "mask lin copy y");
                    } else {
                        CHECK(cudaMemsetAsync(d_y, 0x7F, cpu_y.size() * 4u, stream) == cudaSuccess, "mask lin poison y");
                    }
                    CHECK(fitq_linear_forward_f32(dmat, ws, d_x, d_y, M, false, acc, stream, err), ("mask linear: " + err).c_str());
                    std::vector<float> gpu_y(cpu_y.size());
                    CHECK(cudaMemcpyAsync(gpu_y.data(), d_y, gpu_y.size() * 4u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "mask lin d2h");
                    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "mask lin sync");
                    cudaFree(d_x); cudaFree(d_y);
                    char lbl[160];
                    std::snprintf(lbl, sizeof(lbl), "mask linear M=%u acc=%d rot_in=%u rot_out=%u", M, acc ? 1 : 0, rot_in, rot_out);
                    check_parity_f32(cpu_y.data(), gpu_y.data(), cpu_y.size(), 1e-3, 5e-4, lbl);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t r = 0; r < N; ++r) {
                            if (((h_mask[r >> 5] >> (r & 31u)) & 1u) == 0u) {
                                const float want = acc ? h_init[static_cast<size_t>(m) * N + r] : 0.0f;
                                CHECK(gpu_y[static_cast<size_t>(m) * N + r] == want, "masked linear output exact");
                            }
                        }
                    }
                }
            }

            // 3. BF16/FP16 I/O (fitq_linear_forward_f16_to_f32 & fitq_linear_forward_f16_to_f16) with output_mask
            if (rot_in == 128u) {
                for (uint32_t M : {1u, 4u, 5u, 8u, 64u, 100u}) {
                    for (int is_bf16 : {0, 1}) {
                        for (bool acc : {false, true}) {
                            std::vector<uint16_t> h_x16(static_cast<size_t>(M) * ldx, 0u);
                            std::vector<float> h_xf(static_cast<size_t>(M) * K, 0.0f);
                            std::vector<uint16_t> h_init16(static_cast<size_t>(M) * ldy, 0u);
                            std::vector<float> h_initf(static_cast<size_t>(M) * N, 0.0f);
                            for (uint32_t m = 0; m < M; ++m) {
                                for (uint32_t c = 0; c < K; ++c) {
                                    const float raw = (static_cast<float>(static_cast<int>(xorshift32(seed) & 2047u) - 1024)) / 1024.0f;
                                    if (is_bf16) {
                                        const uint16_t b = f32_to_bf16_bits(raw);
                                        h_x16[static_cast<size_t>(m) * ldx + c] = b;
                                        h_xf[static_cast<size_t>(m) * K + c] = bf16_bits_to_f32(b);
                                    } else {
                                        const uint16_t h = f32_to_f16(raw);
                                        h_x16[static_cast<size_t>(m) * ldx + c] = h;
                                        h_xf[static_cast<size_t>(m) * K + c] = f16_to_f32(h);
                                    }
                                }
                                for (uint32_t r = 0; r < N; ++r) {
                                    const float raw = (static_cast<float>(static_cast<int>(xorshift32(seed) & 1023u) - 512)) / 512.0f;
                                    if (is_bf16) {
                                        const uint16_t b = f32_to_bf16_bits(raw);
                                        h_init16[static_cast<size_t>(m) * ldy + r] = b;
                                        h_initf[static_cast<size_t>(m) * N + r] = bf16_bits_to_f32(b);
                                    } else {
                                        const uint16_t h = f32_to_f16(raw);
                                        h_init16[static_cast<size_t>(m) * ldy + r] = h;
                                        h_initf[static_cast<size_t>(m) * N + r] = f16_to_f32(h);
                                    }
                                }
                            }
                            std::vector<float> cpu_y(static_cast<size_t>(M) * N);
                            CHECK(linear_forward_ref_f32(*spec, h_w.data(), h_srow.data(), unit, TileOrder::InputMajor,
                                                         M, N, K, rot_in, ud.h_sign_in, rot_out, ud.h_sign_out, 128u,
                                                         h_xf.data(), cpu_y.data(), h_mask.data()),
                                  "f16_to_f16 cpu ref");
                            if (acc) {
                                for (size_t i = 0; i < cpu_y.size(); ++i) cpu_y[i] += h_initf[i];
                            }

                            uint16_t *d_x16 = nullptr, *d_y16 = nullptr;
                            CHECK(cudaMalloc(&d_x16, h_x16.size() * 2u) == cudaSuccess, "f16io d_x16");
                            CHECK(cudaMalloc(&d_y16, h_init16.size() * 2u) == cudaSuccess, "f16io d_y16");
                            CHECK(cudaMemcpyAsync(d_x16, h_x16.data(), h_x16.size() * 2u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "f16io copy x");
                            CHECK(cudaMemcpyAsync(d_y16, h_init16.data(), h_init16.size() * 2u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "f16io copy y");
                            CHECK(fitq_linear_forward_f16_to_f16(dmat, ws, d_x16, d_y16, M, ldx, ldy, is_bf16 != 0, acc, stream, err),
                                  ("fitq_linear_forward_f16_to_f16: " + err).c_str());
                            std::vector<uint16_t> h_y16(h_init16.size());
                            CHECK(cudaMemcpyAsync(h_y16.data(), d_y16, h_y16.size() * 2u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "f16io d2h");
                            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "f16io sync");
                            cudaFree(d_x16); cudaFree(d_y16);

                            std::vector<float> gpu_yf(static_cast<size_t>(M) * N);
                            for (uint32_t m = 0; m < M; ++m) {
                                for (uint32_t r = 0; r < N; ++r) {
                                    const uint16_t raw = h_y16[static_cast<size_t>(m) * ldy + r];
                                    gpu_yf[static_cast<size_t>(m) * N + r] = is_bf16 ? bf16_bits_to_f32(raw) : f16_to_f32(raw);
                                }
                            }
                            char lbl[160];
                            std::snprintf(lbl, sizeof(lbl), "f16_to_f16 %s M=%u bf16=%d acc=%d rot_out=%u",
                                          spec->name, M, is_bf16, acc ? 1 : 0, rot_out);
                            check_parity_f32(cpu_y.data(), gpu_yf.data(), cpu_y.size(), is_bf16 ? 2e-2 : 5e-3, is_bf16 ? 2e-2 : 5e-3, lbl);
                            for (uint32_t m = 0; m < M; ++m) {
                                for (uint32_t r = 0; r < N; ++r) {
                                    if (((h_mask[r >> 5] >> (r & 31u)) & 1u) == 0u) {
                                        const uint16_t want = acc ? h_init16[static_cast<size_t>(m) * ldy + r] : 0u;
                                        const uint16_t got = h_y16[static_cast<size_t>(m) * ldy + r];
                                        if (!acc) {
                                            CHECK(gpu_yf[static_cast<size_t>(m) * N + r] == 0.0f, "masked f16_to_f16 output zero");
                                        } else {
                                            CHECK(got == want, "masked f16_to_f16 accumulate preserved");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cudaFree(d_buf);
            }
        }
    }
}

void test_relu2_moe_with_output_mask_parity(FitqWorkspace& ws, cudaStream_t stream) {
    constexpr uint32_t kExperts = 8;
    constexpr uint32_t kTopK = 4;
    constexpr uint32_t kHidden = 256;
    static constexpr FitqCode kSc0Codes[kExperts] = {
        FitqCode::Fq2p5, FitqCode::Fq3, FitqCode::Fq3p5, FitqCode::Fq4,
        FitqCode::Fq3, FitqCode::Fq3p5, FitqCode::Fq4, FitqCode::Fq2p5
    };
    static constexpr FitqCode kMixedCodes[kExperts] = {
        FitqCode::Fq2, FitqCode::Fq3, FitqCode::Fq4, FitqCode::Fq6,
        FitqCode::Plain8, FitqCode::Fq3p5, FitqCode::Fq2p5, FitqCode::Fq5
    };

    auto run_relu2_suite = [&](const FitqCode* codes, uint32_t kInter, uint32_t a8_blk,
                               uint32_t rot_in, uint32_t rot_out, float clamp_scale, const char* tag) {
        uint32_t seed = 0x7E100001u ^ (kInter << 3) ^ (a8_blk << 1) ^ rot_in ^ (rot_out << 2) ^
                        (clamp_scale > 0.0f ? 0x55u : 0xAAu);
        auto h_w1_sin = rand_words(kHidden / 32u, seed ^ 0x1111u);
        uint32_t* d_w1_sin = nullptr;
        if (rot_in > 1u) {
            CHECK(cudaMalloc(&d_w1_sin, h_w1_sin.size() * 4u) == cudaSuccess, "malloc relu2 w1_sin");
            CHECK(cudaMemcpyAsync(d_w1_sin, h_w1_sin.data(), h_w1_sin.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess,
                  "copy relu2 w1_sin");
        }

        FitqMoeLayerDevice layer{};
        layer.n_experts = kExperts;
        layer.hidden_dim = kHidden;
        layer.inter_dim = kInter;
        layer.a8_block_size = a8_blk;
        layer.fused_gate_up = true;
        layer.interleaved_gate_up = false;
        layer.activation = FitqMoeActivation::Relu2;
        layer.relu2_clamp_scale = clamp_scale;
        layer.shared_gu_rot_in = rot_in;
        layer.d_shared_gu_sign_in = d_w1_sin;
        layer.h_gate_up.resize(kExperts);
        layer.h_down.resize(kExperts);

        std::vector<void*> allocs;
        std::vector<std::vector<uint8_t>> w1_w(kExperts), w2_w(kExperts);
        std::vector<std::vector<float>> w1_sr(kExperts), w2_sr(kExperts);
        std::vector<std::vector<uint32_t>> w1_sout(kExperts), w1_mask(kExperts);
        std::vector<std::vector<uint32_t>> w2_sin(kExperts), w2_sout(kExperts), w2_mask(kExperts);
        std::vector<FitqDeviceExpertDesc> h_dw1(kExperts), h_dw2(kExperts);
        std::string err;

        for (uint32_t e = 0; e < kExperts; ++e) {
            const FitqCodeSpec* sp = code_spec(codes[e]);
            const bool is_p8 = (codes[e] == FitqCode::Plain8);
            const float unit = is_p8 ? 1.0f : 0.125f;
            auto build = [&](uint32_t N, uint32_t K, std::vector<uint8_t>& w, std::vector<float>& sr,
                             std::vector<uint32_t>& sin, std::vector<uint32_t>& sout, std::vector<uint32_t>& mask,
                             bool with_mask, const uint32_t* shared_sin,
                             FitqDeviceMatrix& dm, FitqDeviceExpertDesc& desc) {
                w.resize(is_p8 ? (static_cast<size_t>(N) * K)
                               : (static_cast<size_t>(N / 16u) * (K / 16u) * static_cast<size_t>(sp->W) * 4u));
                for (auto& b : w) b = static_cast<uint8_t>(xorshift32(seed) & 0xFFu);
                sr.resize(N);
                for (auto& v : sr) v = 0.05f + 0.1f * (static_cast<float>(xorshift32(seed) & 255u) / 255.0f);
                sin = rand_words(K / 32u, xorshift32(seed));
                sout = rand_words(N / 32u, xorshift32(seed));
                mask.clear();
                if (with_mask) {
                    mask.assign(N / 32u, 0u);
                    for (uint32_t r = 0; r < N; ++r) {
                        if (((r + e) % 3u) != 0u) mask[r >> 5] |= (1u << (r & 31u));
                    }
                }
                FitqUploadMatrixDesc ud{};
                ud.code = codes[e]; ud.src_order = TileOrder::InputMajor;
                ud.N = N; ud.K = K; ud.rot_in = rot_in; ud.rot_out = rot_out;
                ud.a8_block_size = a8_blk; ud.unit = unit;
                ud.h_weights = w.data(); ud.weight_bytes = w.size(); ud.h_srow_fp32 = sr.data();
                ud.h_sign_in = (rot_in > 1u && shared_sin == nullptr) ? sin.data() : nullptr;
                ud.d_sign_in_shared = (rot_in > 1u) ? shared_sin : nullptr;
                ud.h_sign_out = (rot_out > 1u) ? sout.data() : nullptr;
                ud.h_output_mask = mask.empty() ? nullptr : mask.data();
                const size_t nb = fitq_matrix_device_bytes(ud);
                void* buf = nullptr;
                CHECK(cudaMalloc(&buf, nb) == cudaSuccess, "malloc relu2 mat");
                allocs.push_back(buf);
                CHECK(fitq_upload_matrix(ud, buf, nb, dm, stream, err), ("upload relu2 mat: " + err).c_str());
                desc.code = static_cast<uint8_t>(dm.code);
                desc.needs_s8_bias = dm.needs_s8_bias ? 1u : 0u;
                desc.w_words = static_cast<uint16_t>(sp->W);
                desc.rot_in = dm.rot_in; desc.rot_out = dm.rot_out;
                desc.unit = dm.unit; desc.centre = dm.centre;
                desc.d_weights = dm.d_weights; desc.d_srow = dm.d_srow;
                desc.d_sign_in = dm.d_sign_in; desc.d_sign_out = dm.d_sign_out;
                desc.d_output_mask = dm.d_output_mask;
            };
            // Half of experts have w1 output_mask; every 3rd expert also has w2 output_mask
            build(kInter, kHidden, w1_w[e], w1_sr[e], w2_sin[e], w1_sout[e], w1_mask[e], (e % 2u) == 0u, d_w1_sin,
                  layer.h_gate_up[e], h_dw1[e]);
            build(kHidden, kInter, w2_w[e], w2_sr[e], w2_sin[e], w2_sout[e], w2_mask[e], (e % 3u) == 0u, nullptr,
                  layer.h_down[e], h_dw2[e]);
        }

        FitqDeviceExpertDesc *dw1 = nullptr, *dw2 = nullptr;
        CHECK(cudaMalloc(&dw1, kExperts * sizeof(FitqDeviceExpertDesc)) == cudaSuccess, "malloc relu2 dw1");
        CHECK(cudaMalloc(&dw2, kExperts * sizeof(FitqDeviceExpertDesc)) == cudaSuccess, "malloc relu2 dw2");
        CHECK(cudaMemcpyAsync(dw1, h_dw1.data(), kExperts * sizeof(FitqDeviceExpertDesc), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy dw1");
        CHECK(cudaMemcpyAsync(dw2, h_dw2.data(), kExperts * sizeof(FitqDeviceExpertDesc), cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy dw2");
        layer.d_gate_up = dw1;
        layer.d_down = dw2;

        for (uint32_t M : {1u, 4u, 64u}) {
            auto hx = rand_f32(M * kHidden, seed ^ (M * 19u), 0.45f);
            auto hinit = rand_f32(M * kHidden, seed ^ (M * 37u), 0.25f);
            std::vector<int32_t> hids(M * kTopK);
            std::vector<float> hw(M * kTopK, 0.25f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < kTopK; ++k) hids[m * kTopK + k] = static_cast<int32_t>((m + k * 2u) % kExperts);
            }
            const bool acc = (M == 4u);
            std::vector<float> cpu_y(M * kHidden, 0.0f);
            if (acc) cpu_y = hinit;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < kTopK; ++k) {
                    const uint32_t e = static_cast<uint32_t>(hids[m * kTopK + k]);
                    const FitqCodeSpec* sp = code_spec(codes[e]);
                    const float unit = (codes[e] == FitqCode::Plain8) ? 1.0f : 0.125f;
                    std::vector<float> mid(kInter), act(kInter), out_e(kHidden);
                    CHECK(linear_forward_ref_f32(*sp, w1_w[e].data(), w1_sr[e].data(), unit, TileOrder::InputMajor,
                                                 1, kInter, kHidden, rot_in, (rot_in > 1u) ? h_w1_sin.data() : nullptr,
                                                 rot_out, (rot_out > 1u) ? w1_sout[e].data() : nullptr, a8_blk,
                                                 hx.data() + m * kHidden, mid.data(),
                                                 w1_mask[e].empty() ? nullptr : w1_mask[e].data()),
                          "cpu relu2 w1");
                    for (uint32_t i = 0; i < kInter; ++i) {
                        const float v = mid[i];
                        if (v <= 0.0f) {
                            act[i] = 0.0f;
                        } else {
                            const float c = (clamp_scale > 0.0f) ? (clamp_scale * std::tanh(v / clamp_scale)) : v;
                            act[i] = (c > 0.0f) ? (c * c) : 0.0f;
                        }
                    }
                    CHECK(linear_forward_ref_f32(*sp, w2_w[e].data(), w2_sr[e].data(), unit, TileOrder::InputMajor,
                                                 1, kHidden, kInter, rot_in, (rot_in > 1u) ? w2_sin[e].data() : nullptr,
                                                 rot_out, (rot_out > 1u) ? w2_sout[e].data() : nullptr, a8_blk,
                                                 act.data(), out_e.data(),
                                                 w2_mask[e].empty() ? nullptr : w2_mask[e].data()),
                          "cpu relu2 w2");
                    for (uint32_t j = 0; j < kHidden; ++j) cpu_y[m * kHidden + j] += hw[m * kTopK + k] * out_e[j];
                }
            }

            float *dx = nullptr, *dy = nullptr, *dw = nullptr;
            int32_t* dids = nullptr;
            CHECK(cudaMalloc(&dx, hx.size() * 4u) == cudaSuccess, "relu2 malloc dx");
            CHECK(cudaMalloc(&dy, cpu_y.size() * 4u) == cudaSuccess, "relu2 malloc dy");
            CHECK(cudaMalloc(&dw, hw.size() * 4u) == cudaSuccess, "relu2 malloc dw");
            CHECK(cudaMalloc(&dids, hids.size() * 4u) == cudaSuccess, "relu2 malloc dids");
            CHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "relu2 copy dx");
            if (acc) {
                CHECK(cudaMemcpyAsync(dy, hinit.data(), hinit.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "relu2 copy y init");
            }
            CHECK(cudaMemcpyAsync(dw, hw.data(), hw.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "relu2 copy dw");
            CHECK(cudaMemcpyAsync(dids, hids.data(), hids.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "relu2 copy dids");

            if (!fitq_moe_forward_f32(layer, ws, dx, dids, dw, dy, M, kTopK, acc, stream, err)) {
                std::fprintf(stderr, "FAIL relu2 MoE(%s, M=%u): %s\n", tag, M, err.c_str());
                ++g_failures;
            }
            std::vector<float> gpu_y(cpu_y.size());
            CHECK(cudaMemcpyAsync(gpu_y.data(), dy, gpu_y.size() * 4u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "relu2 copy dy");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "relu2 sync");

            char lbl[160];
            std::snprintf(lbl, sizeof(lbl), "relu2 MoE %s (M=%u, acc=%d)", tag, M, acc ? 1 : 0);
            check_parity_f32(cpu_y.data(), gpu_y.data(), cpu_y.size(), 5e-3, 1e-3, lbl);

            // Bitwise determinism across repeated runs on zero-atomic paths
            if (!acc && (M <= 16u || a8_blk == 128u)) {
                CHECK(cudaMemsetAsync(dy, 0, gpu_y.size() * 4u, stream) == cudaSuccess, "relu2 det zero");
                CHECK(fitq_moe_forward_f32(layer, ws, dx, dids, dw, dy, M, kTopK, false, stream, err), "relu2 det repeat");
                std::vector<float> gpu_y2(cpu_y.size());
                CHECK(cudaMemcpyAsync(gpu_y2.data(), dy, gpu_y2.size() * 4u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "relu2 det d2h");
                CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "relu2 det sync");
                CHECK(std::memcmp(gpu_y.data(), gpu_y2.data(), gpu_y.size() * sizeof(float)) == 0,
                      "relu2 MoE bitwise determinism across repeated runs");
            }

            cudaFree(dx); cudaFree(dy); cudaFree(dw); cudaFree(dids);
        }

        cudaFree(dw1); cudaFree(dw2);
        if (d_w1_sin) cudaFree(d_w1_sin);
        for (void* p : allocs) cudaFree(p);
    };

    // 1. SC0 fast path (decode M=1 k_splits=2, M=4 dedup, M=64 FP16-staged 4w_k128 TC), clamped ReLU^2 (scale=16)
    run_relu2_suite(kSc0Codes, 512u, 128u, 128u, 128u, 16.0f, "sc0-clamped16-a8_128");
    // 2. Mixed V4 + non-V4 (Plain8/Fq2/Fq6) + unclamped ReLU^2 (scale=0)
    run_relu2_suite(kMixedCodes, 256u, 128u, 128u, 128u, 0.0f, "mixed-unclamped-a8_128");
    // 3. Whole-token A8 (a8_blk=0 -> EPILOGUE_MODE=0/1 + fitq_moe_mid_epilogue_kernel with ReLU^2 & output_mask)
    run_relu2_suite(kSc0Codes, 256u, 0u, 128u, 128u, 16.0f, "sc0-clamped16-a8_0");
    // 4. Unrotated fallback path (rot_in=1, rot_out=1 -> fitq_moe_relu2_kernel + output_mask)
    run_relu2_suite(kMixedCodes, 128u, 128u, 1u, 1u, 16.0f, "fallback-unrot-clamped16");
}

}  // namespace

void test_narrow_splitk_determinism(FitqWorkspace& ws, cudaStream_t stream) {
    struct Case {
        FitqCode code;
        uint32_t N;
        uint32_t K;
        uint32_t rot_out;
    };
    const Case cases[] = {
        {FitqCode::Fq6, 256u, 3072u, 128u},
        {FitqCode::Fq5p5, 256u, 3072u, 128u},
        {FitqCode::Fq5, 256u, 3072u, 128u},
        {FitqCode::Plain8, 768u, 3072u, 128u},
        {FitqCode::Fq4, 256u, 2048u, 1u},
    };
    uint32_t seed = 0x51A7BEEFu;
    for (const auto& tc : cases) {
        const FitqCodeSpec* spec = code_spec(tc.code);
        CHECK(spec != nullptr, "splitk det spec");
        if (!spec) continue;
        const size_t w_bytes = (tc.code == FitqCode::Plain8)
            ? (static_cast<size_t>(tc.N) * tc.K)
            : (static_cast<size_t>(tc.N / 16u) * (tc.K / 16u) * static_cast<size_t>(spec->W) * 4u);
        std::vector<uint8_t> h_w(w_bytes);
        for (auto& b : h_w) b = static_cast<uint8_t>(xorshift32(seed) & 0xFFu);
        std::vector<float> h_srow(tc.N);
        for (uint32_t r = 0; r < tc.N; ++r) {
            h_srow[r] = 0.03f + 0.06f * static_cast<float>(xorshift32(seed) & 255u) / 255.0f;
        }
        auto h_sin = rand_words(tc.K / 32u, seed ^ 0x1357u);
        auto h_sout = rand_words(tc.N / 32u, seed ^ 0x2468u);
        const float unit = (tc.code == FitqCode::Plain8) ? 1.0f : 0.08f;

        FitqUploadMatrixDesc ud{};
        ud.code = tc.code; ud.src_order = TileOrder::InputMajor;
        ud.N = tc.N; ud.K = tc.K; ud.rot_in = 128u; ud.rot_out = tc.rot_out;
        ud.a8_block_size = 128u; ud.unit = unit;
        ud.h_weights = h_w.data(); ud.weight_bytes = h_w.size();
        ud.h_srow_fp32 = h_srow.data();
        ud.h_sign_in = h_sin.data();
        ud.h_sign_out = (tc.rot_out > 1u) ? h_sout.data() : nullptr;

        const size_t dbytes = fitq_matrix_device_bytes(ud);
        void* d_buf = nullptr;
        CHECK(cudaMalloc(&d_buf, dbytes) == cudaSuccess, "splitk det malloc");
        FitqDeviceMatrix dmat{};
        std::string err;
        CHECK(fitq_upload_matrix(ud, d_buf, dbytes, dmat, stream, err), ("splitk det upload: " + err).c_str());

        for (uint32_t M : {1u, 4u}) {
            auto h_x = rand_f32(static_cast<size_t>(M) * tc.K, seed ^ (M * 41u));
            std::vector<float> cpu_y(static_cast<size_t>(M) * tc.N);
            CHECK(linear_forward_ref_f32(*spec, h_w.data(), h_srow.data(), unit, TileOrder::InputMajor,
                                         M, tc.N, tc.K, 128u, h_sin.data(), tc.rot_out,
                                         (tc.rot_out > 1u) ? h_sout.data() : nullptr, 128u,
                                         h_x.data(), cpu_y.data()),
                  "splitk det cpu ref");
            float *d_x = nullptr, *d_y = nullptr;
            CHECK(cudaMalloc(&d_x, h_x.size() * 4u) == cudaSuccess, "splitk det d_x");
            CHECK(cudaMalloc(&d_y, cpu_y.size() * 4u) == cudaSuccess, "splitk det d_y");
            CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "splitk det h2d");

            std::vector<float> ref_gpu(cpu_y.size()), cur_gpu(cpu_y.size());
            for (int iter = 0; iter < 16; ++iter) {
                CHECK(cudaMemsetAsync(d_y, 0x7F, cpu_y.size() * 4u, stream) == cudaSuccess, "splitk det poison");
                CHECK(fitq_linear_forward_f32(dmat, ws, d_x, d_y, M, false, false, stream, err),
                      ("splitk det fwd: " + err).c_str());
                CHECK(cudaMemcpyAsync(cur_gpu.data(), d_y, cur_gpu.size() * 4u, cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                      "splitk det d2h");
                CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "splitk det sync");
                if (iter == 0) {
                    ref_gpu = cur_gpu;
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "splitk det parity %s N=%u K=%u M=%u", spec->name, tc.N, tc.K, M);
                    check_parity_f32(cpu_y.data(), ref_gpu.data(), ref_gpu.size(), 1e-3, 1e-3, lbl);
                } else {
                    CHECK(std::memcmp(ref_gpu.data(), cur_gpu.data(), ref_gpu.size() * 4u) == 0,
                          "narrow-N Split-K output must be bit-exact deterministic across repeated runs");
                }
            }
            cudaFree(d_x);
            cudaFree(d_y);
        }
        cudaFree(d_buf);
    }
}

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-dense-decode") == 0) run_bench = true;
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("fitq_cuda_parity_test: SKIP (no CUDA device)\n");
        return 77;
    }

    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");
    FitqWorkspace ws;

    if (run_bench) {
        bench_dense_decode_m1(ws, stream);
        ws.release();
        cudaStreamDestroy(stream);
        return (g_failures > 0) ? 1 : 0;
    }

    // 1. All 15 FITQ 2.0 codes + plain8 (rotated with rot_in=128, rot_out=128, block-128 A8)
    static constexpr FitqCode kV2Codes[] = {
        FitqCode::Fq0p5, FitqCode::Fq0p75, FitqCode::Fq1, FitqCode::Fq1p25, FitqCode::Fq1p5,
        FitqCode::Fq1p75, FitqCode::Fq2, FitqCode::Fq2p5, FitqCode::Fq3, FitqCode::Fq3p5,
        FitqCode::Fq4, FitqCode::Fq4p5, FitqCode::Fq5, FitqCode::Fq5p5, FitqCode::Fq6,
        FitqCode::Plain8,
    };
    for (FitqCode c : kV2Codes) {
        test_code_parity(c, TileOrder::InputMajor, 256, 512, 128, 128, 128, ws, stream);
    }

    // 2. Unrotated path (rot_in=1, rot_out=1)
    test_code_parity(FitqCode::Fq4, TileOrder::InputMajor, 128, 256, 1, 1, 128, ws, stream);
    test_code_parity(FitqCode::Plain8, TileOrder::InputMajor, 128, 256, 1, 1, 128, ws, stream);

    // 3. Whole-token A8 + large rot_in=512
    test_code_parity(FitqCode::Fq6, TileOrder::InputMajor, 128, 512, 512, 1, 0, ws, stream);

    // 3b. accumulate=true regression across a8_blk={64,128}, rot_out={128,1}, M={1,4,64}
    test_linear_accumulate_regression(ws, stream);

    // 4. Mixed-code grouped MoE forward pass (general + SC0 interleaved + fused gated shared + whole-token A8)
    test_mixed_code_moe_parity(ws, stream);
    test_sc0_interleaved_moe_parity(ws, stream);

    // 5. Native FITQ INT8 TC dense prefill (FP16 + BF16 + strided ldx/ldy + fused rot_out=128)
    test_dense_prefill_tc_f16_bf16_parity(ws, stream);

    // 6. output_mask + BF16/FP16 I/O + Relu2 MoE (clamped & unclamped, SC0 + mixed + whole-token A8 + fallback)
    test_output_mask_and_f16_io_parity(ws, stream);
    test_relu2_moe_with_output_mask_parity(ws, stream);
    test_narrow_splitk_determinism(ws, stream);

    ws.release();
    cudaStreamDestroy(stream);

    if (g_failures > 0) {
        std::fprintf(stderr, "fitq_cuda_parity_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("fitq_cuda_parity_test: PASS (all 15 FITQ 2.0 codes + plain8 + accumulate + mixed MoE + dense TC)\n");
    return 0;
}
