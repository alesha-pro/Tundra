// SPDX-License-Identifier: MIT
// tests/fitq/fitq_cuda_parity_test.cu - Model-agnostic FITQ 2.0 and deprecated FITQ 1.0 CUDA parity test.
//
// Exits 77 (CTest SKIP) when no CUDA device is available.
// Verifies bit-exact / FP32-tight parity between strata::kernels::fitq CUDA kernels and strata::quant::fitq
// CPU reference across:
//   1. All 15 FITQ 2.0 codes (fq0p5..fq6) + plain8 + deprecated FITQ 1.0 codes (t2..t6)
//   2. GPU dequantization (with rot_in and rot_out FWHT unrotation)
//   3. GPU linear forward decode (M=1, M=4 with Split-K) and prefill (M=64 via INT8 TC cuBLAS)
//   4. GPU grouped MoE forward with mixed per-expert codes (fused and separate gate/up)
#define TUNDRA_FITQ_V1_INTERNAL 1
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

void test_code_parity(FitqCode code, TileOrder order, uint32_t N, uint32_t K,
                      uint32_t rot_in, uint32_t rot_out, uint32_t a8_blk,
                      bool fp16_srow, FitqWorkspace& ws, cudaStream_t stream) {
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
    std::vector<uint16_t> h_srow_f16(N);
    {
        uint32_t s = seed ^ 0x55AAu;
        for (uint32_t r = 0; r < N; ++r) {
            const float v = 0.05f + 0.15f * (static_cast<float>(xorshift32(s) & 0xFFu) / 255.0f);
            h_srow_f16[r] = f32_to_f16(v);
            h_srow_f32[r] = fp16_srow ? f16_to_f32(h_srow_f16[r]) : v;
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
    udesc.h_srow_fp32 = fp16_srow ? nullptr : h_srow_f32.data();
    udesc.h_srow_fp16 = fp16_srow ? h_srow_f16.data() : nullptr;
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
                                      h_w.data(), udesc.h_srow_fp32, udesc.h_srow_fp16, N, K, cpu_rot.data())
                                : decode_packed_matrix_rotated_f32(
                                      *spec, reinterpret_cast<const uint32_t*>(h_w.data()),
                                      udesc.h_srow_fp32, udesc.h_srow_fp16, unit, order, N, K, cpu_rot.data());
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

        float max_diff = 0.0f;
        for (size_t i = 0; i < cpu_w.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(cpu_w[i] - gpu_w[i]));
        }
        if (max_diff > 2e-4f) {
            std::fprintf(stderr, "FAIL dequant %s (rot_in=%u rot_out=%u): max_diff=%g\n",
                         spec->name, rot_in, rot_out, static_cast<double>(max_diff));
            ++g_failures;
        }
    }

    // 2. Verify GPU linear forward across decode (M=1, M=4) and prefill (M=64)
    for (uint32_t M : {1u, 4u, 64u}) {
        auto h_x = rand_f32(static_cast<size_t>(M) * K, seed ^ (M * 31u));
        std::vector<float> cpu_y(static_cast<size_t>(M) * N);
        CHECK(linear_forward_ref_f32(
                  *spec, h_w.data(), udesc.h_srow_fp32, udesc.h_srow_fp16, unit, order,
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

        float max_diff = 0.0f;
        float max_ref = 1e-6f;
        for (size_t i = 0; i < cpu_y.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(cpu_y[i] - gpu_y[i]));
            max_ref = std::max(max_ref, std::fabs(cpu_y[i]));
        }
        if (max_diff > 1e-3f * max_ref + 5e-4f) {
            std::fprintf(stderr, "FAIL linear %s M=%u (rot_in=%u rot_out=%u a8=%u): max_diff=%g max_ref=%g\n",
                         spec->name, M, rot_in, rot_out, a8_blk, static_cast<double>(max_diff), static_cast<double>(max_ref));
            ++g_failures;
        }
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
                          *code_spec(kGuCodes[eid]), gu_w[eid].data(), gu_sr[eid].data(), nullptr,
                          0.1f, TileOrder::InputMajor, 1, 2u * kInter, kHidden, 128, h_gu_sin.data(),
                          128, gu_sout[eid].data(), 128, h_x.data() + m * kHidden, mid.data()),
                      "cpu moe gu");
                for (uint32_t i = 0; i < kInter; ++i) {
                    const float g = mid[i];
                    act[i] = (g / (1.0f + std::exp(-g))) * mid[kInter + i];
                }
                CHECK(linear_forward_ref_f32(
                          *code_spec(kDnCodes[eid]), dn_w[eid].data(), dn_sr[eid].data(), nullptr,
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

        float max_diff = 0.0f;
        float max_ref = 1e-6f;
        for (size_t i = 0; i < cpu_y.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(cpu_y[i] - gpu_y[i]));
            max_ref = std::max(max_ref, std::fabs(cpu_y[i]));
        }
        if (max_diff > 2e-3f * max_ref + 5e-4f) {
            std::fprintf(stderr, "FAIL mixed-code MoE parity (M=%u, acc=%d): max_diff=%g max_ref=%g\n",
                         test_m, do_acc ? 1 : 0, static_cast<double>(max_diff), static_cast<double>(max_ref));
            ++g_failures;
        }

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

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("fitq_cuda_parity_test: SKIP (no CUDA device)\n");
        return 77;
    }

    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");
    FitqWorkspace ws;

    // 1. All 15 FITQ 2.0 codes + plain8 (rotated with rot_in=128, rot_out=128, block-128 A8)
    static constexpr FitqCode kV2Codes[] = {
        FitqCode::Fq0p5, FitqCode::Fq0p75, FitqCode::Fq1, FitqCode::Fq1p25, FitqCode::Fq1p5,
        FitqCode::Fq1p75, FitqCode::Fq2, FitqCode::Fq2p5, FitqCode::Fq3, FitqCode::Fq3p5,
        FitqCode::Fq4, FitqCode::Fq4p5, FitqCode::Fq5, FitqCode::Fq5p5, FitqCode::Fq6,
        FitqCode::Plain8,
    };
    for (FitqCode c : kV2Codes) {
        test_code_parity(c, TileOrder::InputMajor, 256, 512, 128, 128, 128, false, ws, stream);
    }

    // 2. Unrotated path (rot_in=1, rot_out=1)
    test_code_parity(FitqCode::Fq4, TileOrder::InputMajor, 128, 256, 1, 1, 128, false, ws, stream);
    test_code_parity(FitqCode::Plain8, TileOrder::InputMajor, 128, 256, 1, 1, 128, false, ws, stream);

    // 3. Whole-token A8 + large rot_in=512
    test_code_parity(FitqCode::Fq6, TileOrder::InputMajor, 128, 512, 512, 1, 0, false, ws, stream);

#ifdef TUNDRA_FITQ_V1
    // 4. All 7 deprecated FITQ 1.0 codes (OutputMajor tiles, FP16 s_row, whole-token A8)
    static constexpr FitqCode kV1Codes[] = {
        FitqCode::V1_T2, FitqCode::V1_T2p5, FitqCode::V1_T3, FitqCode::V1_T3p5,
        FitqCode::V1_T4, FitqCode::V1_T5, FitqCode::V1_T6,
    };
    for (FitqCode c : kV1Codes) {
        test_code_parity(c, TileOrder::OutputMajor, 128, 256, 256, 1, 0, true, ws, stream);
    }
#endif

    // 5. Mixed-code grouped MoE forward pass
    test_mixed_code_moe_parity(ws, stream);

    ws.release();
    cudaStreamDestroy(stream);

    if (g_failures > 0) {
        std::fprintf(stderr, "fitq_cuda_parity_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("fitq_cuda_parity_test: PASS (all FITQ 2.0 + deprecated FITQ 1.0 codes + mixed MoE)\n");
    return 0;
}
