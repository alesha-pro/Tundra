// SPDX-License-Identifier: MIT
//
// CUDA parity, sanitizer, concurrency, and CUDA Graph tests for LoraBankGPU.
// Compares y_base + sum_i (alpha_i / r_i) * scale_i * B_i(A_i(x)) against an
// explicit FP64 host reference across T = {1, 4, 8, 16, 129},
// r = {4, 8, 16, 32, 64}, F32/F16/BF16 weights and F32/F16/BF16 activations.

#include "tundra/gpu_plugins/lora_expert.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tundra::core;
using namespace tundra::gpu_plugins;

#define REQUIRE(cond)                                                                     \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            throw std::runtime_error(std::string("FAIL ") + __FILE__ + ":" +              \
                                     std::to_string(__LINE__) + ": " #cond);              \
        }                                                                                 \
    } while (false)

void cuda_check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(err));
    }
}

struct CudaStream {
    cudaStream_t s = nullptr;
    CudaStream() { cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
    ~CudaStream() {
        if (s != nullptr) (void)cudaStreamDestroy(s);
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    operator cudaStream_t() const noexcept { return s; }
    void sync() const { cuda_check(cudaStreamSynchronize(s), "cudaStreamSynchronize"); }
};

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    std::size_t count = 0;

    explicit DevBuf(std::size_t n) : count(n) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr), (std::max)(n, std::size_t{1}) * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& host) {
        REQUIRE(host.size() == count);
        if (count > 0u) {
            cuda_check(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
            // Default-stream pageable H2D does not order against cudaStreamNonBlocking consumers;
            // synchronize device before returning so subsequent nonblocking launches see final bytes.
            cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after H2D");
        }
    }
    std::vector<T> download() const {
        std::vector<T> out(count);
        if (count > 0u) {
            cuda_check(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        }
        return out;
    }
};

std::vector<uint8_t> encode_weights(const std::vector<float>& vals, LoraDType dt) {
    std::vector<uint8_t> out(vals.size() * lora_dtype_bytes(dt));
    for (std::size_t i = 0; i < vals.size(); ++i) {
        if (dt == LoraDType::F32) {
            std::memcpy(out.data() + i * 4u, &vals[i], 4u);
        } else if (dt == LoraDType::F16) {
            const uint16_t h = lora_f32_to_f16(vals[i]);
            std::memcpy(out.data() + i * 2u, &h, 2u);
        } else {
            const uint16_t bf = lora_f32_to_bf16(vals[i]);
            std::memcpy(out.data() + i * 2u, &bf, 2u);
        }
    }
    return out;
}

double decode_weight_f64(const std::vector<uint8_t>& bytes, LoraDType dt, std::size_t idx) {
    if (dt == LoraDType::F32) {
        float v = 0.0f;
        std::memcpy(&v, bytes.data() + idx * 4u, 4u);
        return static_cast<double>(v);
    }
    uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + idx * 2u, 2u);
    if (dt == LoraDType::F16) return static_cast<double>(lora_f16_to_f32(bits));
    return static_cast<double>(lora_bf16_to_f32(bits));
}

std::vector<float> make_vals(std::size_t n, float step, int seed) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        const int c = static_cast<int>((i * 23u + static_cast<std::size_t>(seed) * 41u) % 37u) - 18;
        v[i] = static_cast<float>(c) * step;
    }
    return v;
}

LoraPairData make_pair(int32_t layer,
                       LoraTarget target,
                       int32_t n_in,
                       int32_t n_out,
                       int32_t rank,
                       LoraDType a_dt,
                       LoraDType b_dt,
                       int seed) {
    LoraPairData p;
    p.base_name = (layer < 0 ? std::string("output.weight")
                             : ("blk." + std::to_string(layer) + "." + lora_target_name(target) + ".weight"));
    p.layer = layer;
    p.target = target;
    p.n_in = n_in;
    p.n_out = n_out;
    p.rank = rank;
    p.a_type = a_dt;
    p.b_type = b_dt;
    p.a_bytes = encode_weights(make_vals(static_cast<std::size_t>(n_in) * static_cast<std::size_t>(rank), 0.03125f, seed), a_dt);
    p.b_bytes = encode_weights(make_vals(static_cast<std::size_t>(rank) * static_cast<std::size_t>(n_out), 0.03125f, seed + 7), b_dt);
    return p;
}

void host_ref_apply_f64(const std::vector<LoraAdapterData>& adapters,
                        int32_t layer,
                        LoraTarget target,
                        const std::vector<double>& x_exact,
                        int64_t x_ld,
                        std::vector<double>& y_accum,
                        int64_t y_ld,
                        int n_tok) {
    for (const LoraAdapterData& ad : adapters) {
        if (ad.user_scale == 0.0f) continue;
        for (const LoraPairData& p : ad.pairs) {
            if (p.layer != layer || p.target != target) continue;
            const double scale = static_cast<double>(ad.pair_effective_scale(p));
            if (scale == 0.0) continue;
            for (int t = 0; t < n_tok; ++t) {
                std::vector<double> tmp(static_cast<std::size_t>(p.rank), 0.0);
                for (int k = 0; k < p.rank; ++k) {
                    double s = 0.0;
                    for (int i = 0; i < p.n_in; ++i) {
                        const double xv = x_exact[static_cast<std::size_t>(t) * static_cast<std::size_t>(x_ld) +
                                                  static_cast<std::size_t>(i)];
                        const double av = decode_weight_f64(
                            p.a_bytes, p.a_type, static_cast<std::size_t>(k) * static_cast<std::size_t>(p.n_in) +
                                                 static_cast<std::size_t>(i));
                        s += xv * av;
                    }
                    tmp[static_cast<std::size_t>(k)] = s;
                }
                for (int o = 0; o < p.n_out; ++o) {
                    double s = 0.0;
                    for (int k = 0; k < p.rank; ++k) {
                        const double bv = decode_weight_f64(
                            p.b_bytes, p.b_type, static_cast<std::size_t>(o) * static_cast<std::size_t>(p.rank) +
                                                 static_cast<std::size_t>(k));
                        s += bv * tmp[static_cast<std::size_t>(k)];
                    }
                    y_accum[static_cast<std::size_t>(t) * static_cast<std::size_t>(y_ld) +
                            static_cast<std::size_t>(o)] += scale * s;
                }
            }
        }
    }
}

void run_single_parity_case(int n_tok,
                            int rank,
                            LoraDType w_dt,
                            LoraDType act_dt,
                            int n_in,
                            int n_out,
                            int x_pad,
                            int y_pad) {
    LoraAdapterData ad;
    ad.path = "parity.lora.gguf";
    ad.alpha = 16.0f;
    ad.user_scale = 0.85f;
    ad.max_rank = rank;
    ad.digest = 0x12345678ULL ^ static_cast<uint64_t>(rank * 131 + static_cast<int>(w_dt));
    ad.pairs.push_back(make_pair(0, LoraTarget::AttnQ, n_in, n_out, rank, w_dt, w_dt, rank + n_tok));

    LoraBankGPU bank;
    std::string err;
    REQUIRE(bank.init({ad}, 2, err));
    REQUIRE(bank.active() && bank.has(0, LoraTarget::AttnQ) && bank.has_qsa(0) && !bank.has_gdn(0));

    const int64_t x_ld = n_in + x_pad;
    const int64_t y_ld = n_out + y_pad;
    const std::size_t x_total = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(x_ld);
    const std::size_t y_total = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(y_ld);

    const std::vector<float> x_raw = make_vals(x_total, 0.0625f, 100 + n_tok);
    const std::vector<float> y_init = make_vals(y_total, 0.125f, 200 + rank);

    std::vector<double> x_exact(x_total, 0.0);
    std::vector<double> y_ref(y_init.begin(), y_init.end());

    DevBuf<float> d_y(y_total);
    d_y.upload(y_init);
    CudaStream stream;

    if (act_dt == LoraDType::F32) {
        for (std::size_t i = 0; i < x_total; ++i) x_exact[i] = static_cast<double>(x_raw[i]);
        DevBuf<float> d_x(x_total);
        d_x.upload(x_raw);
        cuda_check(bank.apply_f32(0, LoraTarget::AttnQ, d_x.ptr, x_ld, d_y.ptr, y_ld, n_tok, stream), "apply_f32");
        stream.sync();
    } else if (act_dt == LoraDType::F16) {
        std::vector<uint16_t> x_h(x_total);
        for (std::size_t i = 0; i < x_total; ++i) {
            x_h[i] = lora_f32_to_f16(x_raw[i]);
            x_exact[i] = static_cast<double>(lora_f16_to_f32(x_h[i]));
        }
        DevBuf<uint16_t> d_x(x_total);
        d_x.upload(x_h);
        cuda_check(bank.apply_f16(0, LoraTarget::AttnQ, d_x.ptr, x_ld, d_y.ptr, y_ld, n_tok, stream), "apply_f16");
        stream.sync();
    } else {
        std::vector<uint16_t> x_bf(x_total);
        for (std::size_t i = 0; i < x_total; ++i) {
            x_bf[i] = lora_f32_to_bf16(x_raw[i]);
            x_exact[i] = static_cast<double>(lora_bf16_to_f32(x_bf[i]));
        }
        DevBuf<uint16_t> d_x(x_total);
        d_x.upload(x_bf);
        cuda_check(bank.apply_bf16(0, LoraTarget::AttnQ, d_x.ptr, x_ld, d_y.ptr, y_ld, n_tok, stream), "apply_bf16");
        stream.sync();
    }

    host_ref_apply_f64({ad}, 0, LoraTarget::AttnQ, x_exact, x_ld, y_ref, y_ld, n_tok);
    const std::vector<float> y_gpu = d_y.download();

    double max_abs_err = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        for (int o = 0; o < static_cast<int>(y_ld); ++o) {
            const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(y_ld) +
                                    static_cast<std::size_t>(o);
            if (o >= n_out) {
                // Stride padding columns must remain bit-for-bit untouched.
                REQUIRE(std::memcmp(&y_gpu[idx], &y_init[idx], sizeof(float)) == 0);
            } else {
                REQUIRE(std::isfinite(y_gpu[idx]));
                const double diff = std::fabs(static_cast<double>(y_gpu[idx]) - y_ref[idx]);
                max_abs_err = (std::max)(max_abs_err, diff);
            }
        }
    }
    REQUIRE(max_abs_err < 5e-5);
}

void test_inactive_and_zero_scale() {
    LoraBankGPU bank;
    REQUIRE(!bank.active());
    REQUIRE(!bank.has(0, LoraTarget::AttnQ) && !bank.has_head());

    CudaStream stream;
    DevBuf<float> d_x(32), d_y(32);
    const std::vector<float> x = make_vals(32, 0.25f, 1);
    const std::vector<float> y0 = make_vals(32, 0.5f, 2);
    d_x.upload(x);
    d_y.upload(y0);

    // Uninitialized / empty bank is a 0-launch no-op.
    cuda_check(bank.apply_f32(0, LoraTarget::AttnQ, d_x.ptr, 16, d_y.ptr, 16, 2, stream), "empty apply_f32");
    stream.sync();
    std::vector<float> y_out = d_y.download();
    REQUIRE(std::memcmp(y_out.data(), y0.data(), y0.size() * sizeof(float)) == 0);

    // Adapter with user_scale == 0.0f skips GPU upload and remains inactive (zero VRAM, bit-for-bit no-op).
    LoraAdapterData zero_ad;
    zero_ad.path = "zero.lora.gguf";
    zero_ad.alpha = 32.0f;
    zero_ad.user_scale = 0.0f;
    zero_ad.max_rank = 16;
    zero_ad.digest = 0x999ULL;
    zero_ad.pairs.push_back(make_pair(0, LoraTarget::AttnQ, 16, 16, 16, LoraDType::F16, LoraDType::F16, 9));

    std::string err;
    REQUIRE(bank.init({zero_ad}, 4, err));
    REQUIRE(!bank.active());
    REQUIRE(bank.max_rank() == 0 && bank.active_pair_count() == 0u);
    cuda_check(bank.apply_f32(0, LoraTarget::AttnQ, d_x.ptr, 16, d_y.ptr, 16, 2, stream), "scale=0 apply_f32");
    stream.sync();
    y_out = d_y.download();
    REQUIRE(std::memcmp(y_out.data(), y0.data(), y0.size() * sizeof(float)) == 0);

    // P2-J: Adapter at user_scale == 1.0f with all-zero A or all-zero B (including -0.0) stays inactive
    // before setting any layer/head bitmasks, and mixed zero+nonzero activates only the nonzero pair.
    auto make_zero_bytes = [](std::size_t elems, LoraDType dt, bool neg_zero) {
        std::vector<uint8_t> raw;
        if (dt == LoraDType::F32) {
            const uint32_t bits = neg_zero ? 0x80000000u : 0x00000000u;
            raw.resize(elems * 4u);
            for (std::size_t i = 0; i < elems; ++i) std::memcpy(raw.data() + i * 4u, &bits, 4u);
        } else {
            const uint16_t bits = neg_zero ? 0x8000u : 0x0000u;
            raw.resize(elems * 2u);
            for (std::size_t i = 0; i < elems; ++i) std::memcpy(raw.data() + i * 2u, &bits, 2u);
        }
        return raw;
    };

    LoraAdapterData all_zero_ad;
    all_zero_ad.path = "all_zero_weights.lora.gguf";
    all_zero_ad.alpha = 16.0f;
    all_zero_ad.user_scale = 1.0f;
    all_zero_ad.max_rank = 8;
    all_zero_ad.digest = 0x777ULL;
    LoraPairData zp_a = make_pair(0, LoraTarget::AttnQ, 16, 16, 8, LoraDType::F16, LoraDType::F16, 11);
    zp_a.a_bytes = make_zero_bytes(16 * 8, LoraDType::F16, /*neg_zero=*/true);
    LoraPairData zp_b = make_pair(-1, LoraTarget::LmHead, 16, 32, 8, LoraDType::BF16, LoraDType::F32, 12);
    zp_b.b_bytes = make_zero_bytes(8 * 32, LoraDType::F32, /*neg_zero=*/false);
    all_zero_ad.pairs.push_back(std::move(zp_a));
    all_zero_ad.pairs.push_back(std::move(zp_b));

    REQUIRE(bank.init({all_zero_ad}, 4, err));
    REQUIRE(!bank.active());
    REQUIRE(!bank.has_layer(0) && !bank.has_head() && bank.active_pair_count() == 0u);

    // Mixed adapter: zero pair on layer 0 + nonzero pair on layer 1 -> only layer 1 is active.
    LoraAdapterData mixed_ad = all_zero_ad;
    mixed_ad.pairs.push_back(make_pair(1, LoraTarget::AttnK, 16, 16, 8, LoraDType::F16, LoraDType::F16, 13));
    REQUIRE(bank.init({mixed_ad}, 4, err));
    REQUIRE(bank.active());
    REQUIRE(!bank.has_layer(0) && !bank.has_head() && bank.has_layer(1) && bank.has(1, LoraTarget::AttnK));
    REQUIRE(bank.active_pair_count() == 1u);

    // P2-F & P2-G: Invalid strides / null pointers / malformed PairEntry bounds return explicit errors.
    REQUIRE(bank.apply_f32(1, LoraTarget::AttnK, nullptr, 16, d_y.ptr, 16, 1, stream) == cudaErrorInvalidValue);
    REQUIRE(bank.apply_f32(1, LoraTarget::AttnK, d_x.ptr, 8, d_y.ptr, 16, 1, stream) == cudaErrorInvalidValue);
    REQUIRE(bank.apply_f32(1, LoraTarget::AttnK, d_x.ptr, 16, d_y.ptr, 8, 1, stream) == cudaErrorInvalidValue);

    LoraAdapterData bad_pair_ad;
    bad_pair_ad.path = "bad_pair.lora.gguf";
    bad_pair_ad.alpha = 16.0f;
    bad_pair_ad.user_scale = 1.0f;
    LoraPairData bad_p = make_pair(0, LoraTarget::AttnQ, 16, 16, 8, LoraDType::F16, LoraDType::F16, 14);
    bad_p.b_bytes.pop_back();
    bad_pair_ad.pairs.push_back(std::move(bad_p));
    REQUIRE(!bank.init({bad_pair_ad}, 4, err));
}

void test_parity_matrix() {
    const int tokens[] = {1, 4, 8, 16, 129};
    const int ranks[] = {4, 8, 16, 32, 64};
    const LoraDType dtypes[] = {LoraDType::F32, LoraDType::F16, LoraDType::BF16};

    int case_idx = 0;
    for (int T : tokens) {
        for (int r : ranks) {
            for (LoraDType w_dt : dtypes) {
                const LoraDType act_dt = dtypes[case_idx % 3];
                // Non-power-of-two n_in=307, n_out=263 + padded strides (e.g. 2*HV style y_pad).
                run_single_parity_case(T, r, w_dt, act_dt, 307, 263, 19, (T == 16 ? 263 : 11));
                ++case_idx;
            }
        }
    }

    // Full 3x3 (act_dt x w_dt) cross-product at T=8 (DFlash2) and T=129 (multi-chunk prefill), r=32.
    for (int T : {8, 129}) {
        for (LoraDType w_dt : dtypes) {
            for (LoraDType act_dt : dtypes) {
                run_single_parity_case(T, 32, w_dt, act_dt, 257, 193, 7, 13);
            }
        }
    }
    std::printf("parity matrix: T={1,4,8,16,129} x r={4,8,16,32,64} x {F32,F16,BF16} passed\n");
}

void test_stacking_lanes_epilogue_and_cuda_graph() {
    // Two active stacked adapters + one scale=0 adapter, covering GDN ssm_alpha/beta, SharedDown, and LmHead.
    LoraAdapterData ad1;
    ad1.path = "stack1.lora.gguf";
    ad1.alpha = 16.0f;
    ad1.user_scale = 0.75f;
    ad1.max_rank = 16;
    ad1.digest = 0xA1ULL;
    ad1.pairs.push_back(make_pair(0, LoraTarget::GdnSsmAlpha, 128, 32, 8, LoraDType::F16, LoraDType::F16, 301));
    ad1.pairs.push_back(make_pair(0, LoraTarget::GdnSsmBeta, 128, 32, 8, LoraDType::BF16, LoraDType::BF16, 302));
    ad1.pairs.push_back(make_pair(0, LoraTarget::SharedDown, 96, 128, 16, LoraDType::F16, LoraDType::BF16, 303));
    ad1.pairs.push_back(make_pair(-1, LoraTarget::LmHead, 128, 257, 16, LoraDType::F16, LoraDType::F16, 304));

    LoraAdapterData ad_zero;
    ad_zero.path = "noop.lora.gguf";
    ad_zero.alpha = 16.0f;
    ad_zero.user_scale = 0.0f;
    ad_zero.max_rank = 64;
    ad_zero.digest = 0xA0ULL;
    ad_zero.pairs.push_back(make_pair(-1, LoraTarget::LmHead, 128, 257, 64, LoraDType::F32, LoraDType::F32, 305));

    LoraAdapterData ad2;
    ad2.path = "stack2.lora.gguf";
    ad2.alpha = 24.0f;
    ad2.user_scale = -0.5f;
    ad2.max_rank = 32;
    ad2.digest = 0xA2ULL;
    ad2.pairs.push_back(make_pair(0, LoraTarget::GdnSsmAlpha, 128, 32, 16, LoraDType::F32, LoraDType::F32, 306));
    ad2.pairs.push_back(make_pair(0, LoraTarget::SharedDown, 96, 128, 32, LoraDType::BF16, LoraDType::F16, 307));
    ad2.pairs.push_back(make_pair(-1, LoraTarget::LmHead, 128, 257, 8, LoraDType::BF16, LoraDType::BF16, 308));

    const std::vector<LoraAdapterData> adapters = {ad1, ad_zero, ad2};
    LoraBankGPU bank;
    std::string err;
    REQUIRE(bank.init(adapters, 4, err));
    REQUIRE(bank.active());
    REQUIRE(bank.max_rank() == 32);
    REQUIRE(bank.active_pair_count() == 7u);
    REQUIRE(bank.has_head() && bank.has_gdn(0) && bank.has_gdn_ab(0) && bank.has_any_gdn_ab());
    REQUIRE(bank.has_shared(0) && !bank.has_qsa(0) && !bank.has_router(0));

    // 1. Concurrent Main + SharedAux stream execution (verified hazard-free under racecheck).
    {
        const int T = 16;
        const std::vector<float> x_head = make_vals(T * 128, 0.05f, 401);
        const std::vector<float> y_head_init = make_vals(T * 257, 0.1f, 402);
        const std::vector<float> x_sh = make_vals(T * 96, 0.05f, 403);
        const std::vector<float> y_sh_init = make_vals(T * 128, 0.1f, 404);

        DevBuf<float> dx_head(x_head.size()), dy_head(y_head_init.size());
        DevBuf<float> dx_sh(x_sh.size()), dy_sh(y_sh_init.size());
        dx_head.upload(x_head);
        dy_head.upload(y_head_init);
        dx_sh.upload(x_sh);
        dy_sh.upload(y_sh_init);

        CudaStream s_main, s_aux;
        for (int iter = 0; iter < 4; ++iter) {
            cuda_check(bank.apply_f32(-1, LoraTarget::LmHead, dx_head.ptr, 128, dy_head.ptr, 257, T,
                                      s_main, LoraStreamLane::Main),
                       "concurrent Main");
            cuda_check(bank.apply_f32(0, LoraTarget::SharedDown, dx_sh.ptr, 96, dy_sh.ptr, 128, T,
                                      s_aux, LoraStreamLane::SharedAux),
                       "concurrent SharedAux");
        }
        s_main.sync();
        s_aux.sync();

        std::vector<double> xh_d(x_head.begin(), x_head.end());
        std::vector<double> yh_ref(y_head_init.begin(), y_head_init.end());
        std::vector<double> xs_d(x_sh.begin(), x_sh.end());
        std::vector<double> ys_ref(y_sh_init.begin(), y_sh_init.end());
        for (int iter = 0; iter < 4; ++iter) {
            host_ref_apply_f64(adapters, -1, LoraTarget::LmHead, xh_d, 128, yh_ref, 257, T);
            host_ref_apply_f64(adapters, 0, LoraTarget::SharedDown, xs_d, 96, ys_ref, 128, T);
        }

        const auto yh_gpu = dy_head.download();
        const auto ys_gpu = dy_sh.download();
        for (std::size_t i = 0; i < yh_gpu.size(); ++i) {
            REQUIRE(std::fabs(static_cast<double>(yh_gpu[i]) - yh_ref[i]) < 1e-4);
        }
        for (std::size_t i = 0; i < ys_gpu.size(); ++i) {
            REQUIRE(std::fabs(static_cast<double>(ys_gpu[i]) - ys_ref[i]) < 1e-4);
        }
    }

    // 2. CUDA Graph capture + multi-replay parity for GDN alpha/beta + gdn_ab_epilogue (T = 8 DFlash2 window).
    {
        const int T = 8;
        const int HV = 32;
        DevBuf<float> d_x(T * 128);
        DevBuf<float> d_alpha(T * HV), d_beta(T * HV);
        DevBuf<float> d_dt(HV), d_ssm_a(HV);
        DevBuf<float> d_gate(T * HV), d_beta_out(T * HV);

        std::vector<float> h_dt(HV), h_ssm_a(HV);
        for (int h = 0; h < HV; ++h) {
            h_dt[h] = (h % 4 == 0) ? 24.0f : (-1.5f + 0.1f * static_cast<float>(h));
            h_ssm_a[h] = -0.25f - 0.02f * static_cast<float>(h);
        }
        d_dt.upload(h_dt);
        d_ssm_a.upload(h_ssm_a);

        CudaStream graph_stream;
        cuda_check(cudaStreamBeginCapture(graph_stream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
        cuda_check(bank.apply_f32(0, LoraTarget::GdnSsmAlpha, d_x.ptr, 128, d_alpha.ptr, HV, T, graph_stream),
                   "capture alpha");
        cuda_check(bank.apply_f32(0, LoraTarget::GdnSsmBeta, d_x.ptr, 128, d_beta.ptr, HV, T, graph_stream),
                   "capture beta");
        cuda_check(LoraBankGPU::gdn_ab_epilogue(
                       d_alpha.ptr, d_beta.ptr, d_dt.ptr, d_ssm_a.ptr, d_gate.ptr, d_beta_out.ptr, HV, T, graph_stream),
                   "capture gdn_ab_epilogue");
        cudaGraph_t graph = nullptr;
        cuda_check(cudaStreamEndCapture(graph_stream, &graph), "EndCapture");

        std::size_t num_nodes = 0;
        cuda_check(cudaGraphGetNodes(graph, nullptr, &num_nodes), "cudaGraphGetNodes");
        // 2 stacked adapters on alpha (4 kernels) + 1 adapter on beta (2 kernels) + 1 epilogue = 7 kernel nodes.
        REQUIRE(num_nodes == 7u);

        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");

        for (int replay = 0; replay < 3; ++replay) {
            const std::vector<float> hx = make_vals(T * 128, 0.04f, 500 + replay * 13);
            const std::vector<float> ha0 = make_vals(T * HV, 0.2f, 600 + replay * 17);
            const std::vector<float> hb0 = make_vals(T * HV, 0.15f, 700 + replay * 19);
            d_x.upload(hx);
            d_alpha.upload(ha0);
            d_beta.upload(hb0);

            cuda_check(cudaGraphLaunch(exec, graph_stream), "cudaGraphLaunch");
            graph_stream.sync();

            std::vector<double> x_d(hx.begin(), hx.end());
            std::vector<double> a_ref(ha0.begin(), ha0.end());
            std::vector<double> b_ref(hb0.begin(), hb0.end());
            host_ref_apply_f64(adapters, 0, LoraTarget::GdnSsmAlpha, x_d, 128, a_ref, HV, T);
            host_ref_apply_f64(adapters, 0, LoraTarget::GdnSsmBeta, x_d, 128, b_ref, HV, T);

            const auto gate_gpu = d_gate.download();
            const auto beta_gpu = d_beta_out.download();
            for (int idx = 0; idx < T * HV; ++idx) {
                const int h = idx % HV;
                const double av = a_ref[idx] + static_cast<double>(h_dt[h]);
                const double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
                const double gate_ref = sp * static_cast<double>(h_ssm_a[h]);
                const double beta_ref = 1.0 / (1.0 + std::exp(-b_ref[idx]));
                REQUIRE(std::fabs(static_cast<double>(gate_gpu[idx]) - gate_ref) < 5e-5);
                REQUIRE(std::fabs(static_cast<double>(beta_gpu[idx]) - beta_ref) < 5e-5);
            }
        }

        cuda_check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
        cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
    }
    std::printf("stacking, Main+SharedAux concurrency, GDN epilogue, and CUDA Graph replay passed\n");
}

void test_routed_activation() {
    constexpr int rows = 9, ff = 640;
    CudaStream stream;
    const auto g = make_vals(rows * ff, 0.075f, 1);
    const auto u = make_vals(rows * ff, 0.125f, 2);
    DevBuf<float> gate(g.size()), up(u.size()), act(u.size());
    DevBuf<uint8_t> hq(rows * (ff / 32) * 36);
    DevBuf<int32_t> start(3), groups(1);
    gate.upload(g);
    up.upload(u);
    start.upload({2, 4, 8});
    groups.upload({2});
    act.upload(std::vector<float>(u.size(), 42.0f));
    hq.upload(std::vector<uint8_t>(hq.count, 37));
    cuda_check(routed_activation(gate.ptr, up.ptr, act.ptr, hq.ptr, start.ptr, groups.ptr, rows, ff, stream), "SwiGLU");
    stream.sync();
    const auto h = act.download();
    const auto bytes = hq.download();
    for (int i = 0; i < rows * ff; i += 32) {
        const bool active = i >= 2 * ff && i < 8 * ff;
        const auto* block = bytes.data() + (i / 32) * 36;
        if (!active) {
            for (int j = 0; j < 36; ++j) REQUIRE(block[j] == 37);
            for (int j = 0; j < 32; ++j) REQUIRE(h[i + j] == 42.0f);
            continue;
        }
        float peak = 0;
        for (int j = i; j < i + 32; ++j) {
            const double ref = g[j] * double(u[j]) / (1.0 + std::exp(-double(g[j])));
            REQUIRE(std::fabs(h[j] - ref) < 1e-6);
            peak = (std::max)(peak, std::fabs(h[j]));
        }
        for (int j = 0; j < 32; ++j)
            REQUIRE(static_cast<int8_t>(block[4 + j]) == std::round(h[i + j] / (peak / 127.0f)));
    }
}

void test_routed(int E, int K, int width, int ff) {
    const bool full_width = width >= 2048;
    int cases = 0;
    const LoraTarget targets[] = {LoraTarget::MoeGateExps, LoraTarget::MoeUpExps, LoraTarget::MoeDownExps};
    CudaStream stream;
    LoraBankGPU bank;
    std::string err;
    double max_error = 0;
    for (auto dt : {LoraDType::F16, LoraDType::BF16, LoraDType::F32}) {
        for (int rank : {4, 8, 16, 32}) {
            if (full_width && (dt != LoraDType::F16 || rank != 4)) continue;
            std::vector<LoraAdapterData> adapters(2);
            for (int a = 0; a < 2; ++a) {
                auto& ad = adapters[a];
                ad.alpha = static_cast<float>(rank);
                ad.user_scale = a ? 0.5f : 0.7f;
                for (auto target : targets) {
                    const int seed = a + 5 * static_cast<int>(target);
                    const bool down = target == LoraTarget::MoeDownExps;
                    auto p = make_pair(0, target, down ? ff : width, down ? width : ff, rank, dt, dt, seed);
                    p.n_experts = E;
                    p.a_bytes = encode_weights(make_vals(E * rank * p.n_in, 0.01f, seed), dt);
                    p.b_bytes = encode_weights(make_vals(E * rank * p.n_out, 0.01f, seed + 1), dt);
                    if (!a) std::fill_n(p.a_bytes.begin(), rank * p.n_in * lora_dtype_bytes(dt), 0);
                    ad.pairs.push_back(std::move(p));
                }
            }
            REQUIRE(bank.init(adapters, 1, err, K));
            REQUIRE(bank.has_moe_exps(0) && !bank.has_moe_exps(1));
            REQUIRE(bank.active_pair_count() == 6);
            for (int t : {1, 4, 8, 16, 129}) {
                if (full_width && t > 4) continue;
                ++cases;
                const int rows = t * K;
                DevBuf<int32_t> ids(rows), dst(rows), tok(rows), bounds(2), count(1);
                std::vector<int32_t> d(rows), tokens(rows), e(rows);
                for (int i = 0; i < rows; ++i) {
                    d[i] = rows - 1 - i;
                    tokens[i] = d[i] / K;
                }
                dst.upload(d);
                tok.upload(tokens);
                bounds.upload({2, rows});
                count.upload({1});
                const auto x = make_vals(t * width, 0.017f, 3);
                const auto act = make_vals(rows * ff, 0.015f, 4);
                DevBuf<float> dx(x.size()), dh(act.size()), gate(rows * ff), up(rows * ff), down(rows * width);
                dx.upload(x);
                dh.upload(act);
                DevBuf<float>* outputs[] = {&gate, &up, &down};
                for (int layout : {0, 1, 2}) {
                    const bool sorted = layout != 0;
                    const bool prompt = layout == 2;
                    RoutedRows plan{ids.ptr, rows, K};
                    if (sorted) plan = {ids.ptr, rows, K, tok.ptr, dst.ptr, bounds.ptr, count.ptr};
                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
                    if (prompt) {
                        // The reverse permutation is its own inverse. Grouped prompt
                        // down rows stay sorted until the model's weighted combine.
                        PromptExpertScratch scratch{};
                        PromptExpertBatch batch{};
                        batch.count = 1;
                        batch.bounds[0] = 2;
                        batch.bounds[1] = rows;
                        cuda_check(bank.prepare_prompt(scratch, ids.ptr, dst.ptr, rows, width, ff, stream), "sort prompt");
                        cuda_check(bank.upload_batch(scratch.plan, batch, stream), "group bounds");
                        plan = {scratch.sorted_ids, rows, K, tok.ptr, scratch.identity,
                                scratch.plan->bounds, &scratch.plan->count};
                    }
                    for (int j = 0; j < 3; ++j)
                        cuda_check(bank.apply_moe(0, targets[j], plan, j == 2 ? dh.ptr : dx.ptr,
                            j == 2 ? ff : width, outputs[j]->ptr, j == 2 ? width : ff, stream), "routed");
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
                    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                    for (int replay = 0; replay < 2; ++replay) {
                        for (int i = 0; i < rows; ++i)
                            e[i] = i % 7 == 1 ? E - 1 : ((i * 71 + 13 * replay) % E);
                        e[2] = -1;
                        e[3] = E;
                        ids.upload(e);
                        for (auto* output : outputs) output->upload(std::vector<float>(output->count, 0.125f));
                        cuda_check(cudaGraphLaunch(exec, stream), "replay");
                        stream.sync();
                        for (int j = 0; j < 3; ++j) {
                            const auto y = outputs[j]->download();
                            std::vector<double> ref(y.size(), 0.125);
                            for (const auto& ad : adapters) {
                                const auto& p = ad.pairs[j];
                                for (int i = sorted ? 2 : 0; i < rows; ++i) {
                                    const int slot = sorted ? d[i] : i;
                                    const int expert = e[slot];
                                    if (expert < 0 || expert >= E) continue;
                                    const auto* v = j == 2 ? act.data() + i * ff : x.data() + slot / K * width;
                                    std::vector<double> a(rank);
                                    for (int k = 0; k < rank; ++k)
                                        for (int c = 0; c < p.n_in; ++c)
                                            a[k] += v[c] * decode_weight_f64(p.a_bytes, dt, (expert * rank + k) * p.n_in + c);
                                    for (int o = 0; o < p.n_out; ++o) {
                                        double b = 0;
                                        for (int k = 0; k < rank; ++k)
                                            b += a[k] * decode_weight_f64(p.b_bytes, dt, (expert * p.n_out + o) * rank + k);
                                        ref[(j == 2 && !prompt ? slot : i) * p.n_out + o] += b * ad.pair_effective_scale(p);
                                    }
                                }
                            }
                            for (std::size_t i = 0; i < y.size(); ++i) {
                                const double error = std::fabs(y[i] - ref[i]);
                                REQUIRE(error < 3e-5);
                                max_error = (std::max)(max_error, error);
                            }
                        }
                    }
                    cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
                    cuda_check(cudaGraphDestroy(graph), "destroy graph");
                }
            }
            auto& p = adapters.front().pairs.front();
            p.a_bytes.assign(p.a_bytes.size(), 0);
            p.b_bytes.assign(p.b_bytes.size(), 0);
            p.a_bytes.front() = p.b_bytes.back() = 1; // disjoint slices
            adapters.resize(1);
            adapters.front().pairs.resize(1);
            REQUIRE(bank.init(adapters, 1, err) && !bank.active() && !bank.device_bytes());
        }
    }
    std::printf("routed LoRA, E=%d K=%d %dx%d, %d cases x 3 layouts x 2 graph replays, max FP64 error %.9g\n",
                E, K, width, ff, cases, max_error);
}

__global__ void noop_kernel() {}

void test_bf16_and_f16_output_and_wide_targets() {
    // Exercise 64-bit masks (target index >= 32, including OutputHcFn at layer -1 and FfnRoutedUp at layer 1)
    // plus apply_bf16_to_bf16 and apply_f16_to_f16 across multi-chunk T = 129 with stacked adapters.
    LoraAdapterData ad1;
    ad1.path = "wide1.lora.gguf";
    ad1.alpha = 16.0f;
    ad1.user_scale = 0.75f;
    ad1.max_rank = 16;
    ad1.digest = 0xB1ULL;
    ad1.pairs.push_back(make_pair(-1, LoraTarget::OutputHcFn, 128, 4, 8, LoraDType::BF16, LoraDType::BF16, 801));
    ad1.pairs.push_back(make_pair(1, LoraTarget::FfnRoutedUp, 96, 131, 16, LoraDType::F16, LoraDType::BF16, 802));
    ad1.pairs.push_back(make_pair(1, LoraTarget::FfnRoutedDown, 131, 96, 8, LoraDType::F16, LoraDType::F16, 803));

    LoraAdapterData ad2;
    ad2.path = "wide2.lora.gguf";
    ad2.alpha = 8.0f;
    ad2.user_scale = -0.5f;
    ad2.max_rank = 8;
    ad2.digest = 0xB2ULL;
    ad2.pairs.push_back(make_pair(1, LoraTarget::FfnRoutedUp, 96, 131, 8, LoraDType::F32, LoraDType::F16, 804));

    const std::vector<LoraAdapterData> adapters = {ad1, ad2};
    LoraBankGPU bank;
    std::string err;
    REQUIRE(bank.init(adapters, 4, err));
    REQUIRE(bank.active());
    REQUIRE(bank.has(-1, LoraTarget::OutputHcFn) && !bank.has_head());
    REQUIRE(bank.has(1, LoraTarget::FfnRoutedUp) && bank.has(1, LoraTarget::FfnRoutedDown));
    REQUIRE(!bank.has_layer(0) && bank.has_layer(1));

    CudaStream stream;

    // 1. BF16 -> BF16 with stacked adapters (stepwise BF16 RNE per adapter) and padded strides at T = 129.
    {
        const int T = 129;
        const int64_t x_ld = 96 + 7;
        const int64_t y_ld = 131 + 9;
        const std::vector<float> x_raw = make_vals(static_cast<std::size_t>(T * x_ld), 0.0625f, 810);
        const std::vector<float> y_raw = make_vals(static_cast<std::size_t>(T * y_ld), 0.125f, 811);
        std::vector<uint16_t> x_bf(x_raw.size()), y_bf_init(y_raw.size());
        std::vector<double> x_exact(x_raw.size(), 0.0);
        for (std::size_t i = 0; i < x_raw.size(); ++i) {
            x_bf[i] = lora_f32_to_bf16(x_raw[i]);
            x_exact[i] = static_cast<double>(lora_bf16_to_f32(x_bf[i]));
        }
        for (std::size_t i = 0; i < y_raw.size(); ++i) {
            y_bf_init[i] = lora_f32_to_bf16(y_raw[i]);
        }

        DevBuf<uint16_t> d_x(x_bf.size()), d_y(y_bf_init.size());
        d_x.upload(x_bf);
        d_y.upload(y_bf_init);
        cuda_check(bank.apply_bf16_to_bf16(1, LoraTarget::FfnRoutedUp, d_x.ptr, x_ld, d_y.ptr, y_ld, T, stream),
                   "apply_bf16_to_bf16");
        stream.sync();

        // Host reference rounds to BF16 after each stacked adapter, matching the kernel.
        std::vector<uint16_t> y_ref_bf = y_bf_init;
        for (const LoraAdapterData& ad : adapters) {
            std::vector<double> delta(y_bf_init.size(), 0.0);
            host_ref_apply_f64({ad}, 1, LoraTarget::FfnRoutedUp, x_exact, x_ld, delta, y_ld, T);
            for (int t = 0; t < T; ++t) {
                for (int o = 0; o < 131; ++o) {
                    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(y_ld) +
                                            static_cast<std::size_t>(o);
                    const float cur = lora_bf16_to_f32(y_ref_bf[idx]);
                    y_ref_bf[idx] = lora_f32_to_bf16(static_cast<float>(static_cast<double>(cur) + delta[idx]));
                }
            }
        }

        const auto y_gpu_bf = d_y.download();
        for (int t = 0; t < T; ++t) {
            for (int o = 0; o < static_cast<int>(y_ld); ++o) {
                const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(y_ld) +
                                        static_cast<std::size_t>(o);
                if (o >= 131) {
                    REQUIRE(y_gpu_bf[idx] == y_bf_init[idx]);
                } else {
                    const float gv = lora_bf16_to_f32(y_gpu_bf[idx]);
                    const float rv = lora_bf16_to_f32(y_ref_bf[idx]);
                    REQUIRE(std::isfinite(gv));
                    REQUIRE(std::fabs(gv - rv) <= 1.0e-2f);
                }
            }
        }
    }

    // 2. F16 -> F16 on FfnRoutedDown and F32 on OutputHcFn (layer -1).
    {
        const int T = 16;
        const std::vector<float> x_raw = make_vals(T * 131, 0.0625f, 820);
        const std::vector<float> y_raw = make_vals(T * 96, 0.125f, 821);
        std::vector<uint16_t> x_h(x_raw.size()), y_h_init(y_raw.size());
        std::vector<double> x_exact(x_raw.size()), y_ref(y_raw.size());
        for (std::size_t i = 0; i < x_raw.size(); ++i) {
            x_h[i] = lora_f32_to_f16(x_raw[i]);
            x_exact[i] = static_cast<double>(lora_f16_to_f32(x_h[i]));
        }
        for (std::size_t i = 0; i < y_raw.size(); ++i) {
            y_h_init[i] = lora_f32_to_f16(y_raw[i]);
            y_ref[i] = static_cast<double>(lora_f16_to_f32(y_h_init[i]));
        }
        DevBuf<uint16_t> d_x(x_h.size()), d_y(y_h_init.size());
        d_x.upload(x_h);
        d_y.upload(y_h_init);
        cuda_check(bank.apply_f16_to_f16(1, LoraTarget::FfnRoutedDown, d_x.ptr, 131, d_y.ptr, 96, T, stream),
                   "apply_f16_to_f16");
        stream.sync();
        host_ref_apply_f64({ad1}, 1, LoraTarget::FfnRoutedDown, x_exact, 131, y_ref, 96, T);
        const auto y_gpu_h = d_y.download();
        for (std::size_t i = 0; i < y_gpu_h.size(); ++i) {
            const float gv = lora_f16_to_f32(y_gpu_h[i]);
            const float rv = lora_f16_to_f32(lora_f32_to_f16(static_cast<float>(y_ref[i])));
            REQUIRE(std::isfinite(gv));
            REQUIRE(std::fabs(gv - rv) <= 2.0e-3f);
        }

        const std::vector<float> x_hc = make_vals(T * 128, 0.05f, 822);
        const std::vector<float> y_hc0 = make_vals(T * 4, 0.1f, 823);
        DevBuf<float> dx_hc(x_hc.size()), dy_hc(y_hc0.size());
        dx_hc.upload(x_hc);
        dy_hc.upload(y_hc0);
        cuda_check(bank.apply_f32(-1, LoraTarget::OutputHcFn, dx_hc.ptr, 128, dy_hc.ptr, 4, T, stream),
                   "apply_f32 OutputHcFn");
        stream.sync();
        std::vector<double> x_hc_d(x_hc.begin(), x_hc.end()), y_hc_ref(y_hc0.begin(), y_hc0.end());
        host_ref_apply_f64({ad1}, -1, LoraTarget::OutputHcFn, x_hc_d, 128, y_hc_ref, 4, T);
        const auto y_hc_gpu = dy_hc.download();
        for (std::size_t i = 0; i < y_hc_gpu.size(); ++i) {
            REQUIRE(std::fabs(static_cast<double>(y_hc_gpu[i]) - y_hc_ref[i]) < 5e-5);
        }
    }
    std::printf("apply_bf16_to_bf16, apply_f16_to_f16, and 64-bit target masks passed\n");
}

// P2-F regression test (run under `--prior-cuda-error`, separate from clean memcheck):
// verifies that a sticky CUDA launch error from a preceding invalid kernel launch is
// surfaced directly to the caller without launching LoRA kernels or corrupting output.
void test_prior_cuda_error() {
    LoraAdapterData ad;
    ad.path = "prior_err.lora.gguf";
    ad.alpha = 16.0f;
    ad.user_scale = 1.0f;
    ad.max_rank = 8;
    ad.digest = 0xEEULL;
    ad.pairs.push_back(make_pair(0, LoraTarget::AttnQ, 16, 16, 8, LoraDType::F16, LoraDType::F16, 901));

    LoraBankGPU bank;
    std::string err;
    REQUIRE(bank.init({ad}, 2, err));
    REQUIRE(bank.active());

    CudaStream stream;
    const std::vector<float> x = make_vals(32, 0.25f, 902);
    const std::vector<float> y0 = make_vals(32, 0.5f, 903);
    DevBuf<float> d_x(32), d_y(32);
    d_x.upload(x);
    d_y.upload(y0);

    // Intentionally trigger an invalid launch configuration (0 blocks).
    noop_kernel<<<0, 1, 0, stream>>>();
    const cudaError_t pre = cudaPeekAtLastError();
    REQUIRE(pre == cudaErrorInvalidConfiguration);

    const cudaError_t got = bank.apply_f32(0, LoraTarget::AttnQ, d_x.ptr, 16, d_y.ptr, 16, 2, stream);
    const cudaError_t post = cudaGetLastError();
    REQUIRE(got == cudaErrorInvalidConfiguration);
    REQUIRE(post == cudaSuccess);

    // Output buffer must remain untouched because apply_f32 bailed out before launching kernels.
    stream.sync();
    const std::vector<float> y_unchanged = d_y.download();
    REQUIRE(std::memcmp(y_unchanged.data(), y0.data(), y0.size() * sizeof(float)) == 0);

    // Subsequent valid call succeeds normally once the sticky error has been consumed.
    cuda_check(bank.apply_f32(0, LoraTarget::AttnQ, d_x.ptr, 16, d_y.ptr, 16, 2, stream), "recovery apply_f32");
    stream.sync();
    const std::vector<float> y_after = d_y.download();
    REQUIRE(std::memcmp(y_after.data(), y0.data(), y0.size() * sizeof(float)) != 0);
    std::printf("lora_gpu_test --prior-cuda-error: sticky CUDA error propagation passed\n");
}

// Phase 2C: live per-request set_adapter_scales (1 -> 0 -> weighted), keep_zero_scale_adapters,
// and BF16 3D MoE apply_moe_bf16_to_bf16 / apply_moe_bf16_to_f32 parity.
void test_phase2c_dynamic_scales_and_bf16_moe() {
    LoraAdapterData ad0;
    ad0.path = "/tmp/alpha.lora.gguf";
    ad0.alpha = 16.0f;
    ad0.user_scale = 1.0f;
    ad0.max_rank = 8;
    ad0.digest = 0x1111ULL;
    ad0.pairs.push_back(make_pair(0, LoraTarget::AttnQ, 64, 48, 8, LoraDType::F16, LoraDType::F16, 1001));

    LoraAdapterData ad1;
    ad1.path = "/tmp/beta.lora.gguf";
    ad1.alpha = 8.0f;
    ad1.user_scale = 0.0f;
    ad1.max_rank = 4;
    ad1.digest = 0x2222ULL;
    ad1.pairs.push_back(make_pair(0, LoraTarget::AttnQ, 64, 48, 4, LoraDType::BF16, LoraDType::BF16, 1002));

    LoraBankGPU bank;
    std::string err;
    REQUIRE(bank.init({ad0, ad1}, 2, err, 0, /*keep_zero_scale_adapters=*/true));
    REQUIRE(bank.loaded_adapter_count() == 2u);
    REQUIRE(bank.default_scales().size() == 2u && bank.default_scales()[0] == 1.0f && bank.default_scales()[1] == 0.0f);
    REQUIRE(bank.adapter_names().size() == 2u && bank.adapter_names()[0] == "alpha" && bank.adapter_names()[1] == "beta");
    REQUIRE(bank.info_lora_adapters().find("alpha:") != std::string::npos);
    REQUIRE(bank.info_lora_adapters().find("beta:") != std::string::npos);
    REQUIRE(bank.active());

    const int T = 4;
    const std::vector<float> x = make_vals(T * 64, 0.0625f, 1010);
    const std::vector<float> y0 = make_vals(T * 48, 0.125f, 1011);
    DevBuf<float> d_x(x.size()), d_y(y0.size());
    d_x.upload(x);
    CudaStream stream;

    // 1. Switch both scales to 0.0 -> inactive, digest==0, bit-exact untouched output!
    REQUIRE(bank.set_adapter_scales({0.0f, 0.0f}, err));
    REQUIRE(!bank.active() && bank.digest() == 0ULL && !bank.has(0, LoraTarget::AttnQ));
    d_y.upload(y0);
    cuda_check(bank.apply_f32(0, LoraTarget::AttnQ, d_x.ptr, 64, d_y.ptr, 48, T, stream), "dyn zero apply_f32");
    stream.sync();
    const auto y_zero = d_y.download();
    REQUIRE(std::memcmp(y_zero.data(), y0.data(), y0.size() * sizeof(float)) == 0);

    // 2. Switch to (0.5, -0.75) -> matches FP64 host reference for weighted sum of both adapters!
    REQUIRE(bank.set_adapter_scales({0.5f, -0.75f}, err));
    REQUIRE(bank.active() && bank.digest() != 0ULL && bank.has(0, LoraTarget::AttnQ));
    d_y.upload(y0);
    cuda_check(bank.apply_f32(0, LoraTarget::AttnQ, d_x.ptr, 64, d_y.ptr, 48, T, stream), "dyn active apply_f32");
    stream.sync();
    const auto y_dyn = d_y.download();
    LoraAdapterData ad0_s = ad0; ad0_s.user_scale = 0.5f;
    LoraAdapterData ad1_s = ad1; ad1_s.user_scale = -0.75f;
    std::vector<double> x_d(x.begin(), x.end()), y_ref(y0.begin(), y0.end());
    host_ref_apply_f64({ad0_s, ad1_s}, 0, LoraTarget::AttnQ, x_d, 64, y_ref, 48, T);
    for (std::size_t i = 0; i < y_dyn.size(); ++i) {
        REQUIRE(std::fabs(static_cast<double>(y_dyn[i]) - y_ref[i]) < 5e-5);
    }

    // 3. Invalid scale vectors rejected cleanly.
    REQUIRE(!bank.set_adapter_scales({1.0f}, err));
    REQUIRE(!bank.set_adapter_scales({1.0f, std::numeric_limits<float>::quiet_NaN()}, err));

    // 4. 3D MoE BF16 -> BF16 (up/gate) and BF16 -> F32 (down) parity.
    const int n_exp = 4, n_in = 64, n_out = 32, r = 8;
    LoraPairData up_p;
    up_p.base_name = "blk.0.ffn_up_exps.weight";
    up_p.layer = 0;
    up_p.target = LoraTarget::MoeUpExps;
    up_p.n_in = n_in;
    up_p.n_out = n_out;
    up_p.rank = r;
    up_p.n_experts = n_exp;
    up_p.a_type = LoraDType::BF16;
    up_p.b_type = LoraDType::BF16;
    up_p.a_bytes = encode_weights(make_vals(static_cast<std::size_t>(n_exp * n_in * r), 0.03125f, 1101), LoraDType::BF16);
    up_p.b_bytes = encode_weights(make_vals(static_cast<std::size_t>(n_exp * r * n_out), 0.03125f, 1102), LoraDType::BF16);

    LoraPairData dn_p;
    dn_p.base_name = "blk.0.ffn_down_exps.weight";
    dn_p.layer = 0;
    dn_p.target = LoraTarget::MoeDownExps;
    dn_p.n_in = n_out;
    dn_p.n_out = n_in;
    dn_p.rank = r;
    dn_p.n_experts = n_exp;
    dn_p.a_type = LoraDType::F16;
    dn_p.b_type = LoraDType::F16;
    dn_p.a_bytes = encode_weights(make_vals(static_cast<std::size_t>(n_exp * n_out * r), 0.03125f, 1103), LoraDType::F16);
    dn_p.b_bytes = encode_weights(make_vals(static_cast<std::size_t>(n_exp * r * n_in), 0.03125f, 1104), LoraDType::F16);

    LoraAdapterData moe_ad;
    moe_ad.path = "moe_bf16.lora.gguf";
    moe_ad.alpha = 8.0f;
    moe_ad.user_scale = 0.75f;
    moe_ad.max_rank = r;
    moe_ad.digest = 0x3333ULL;
    moe_ad.pairs.push_back(up_p);
    moe_ad.pairs.push_back(dn_p);

    LoraBankGPU moe_bank;
    REQUIRE(moe_bank.init({moe_ad}, 2, err, /*prompt_top_k=*/2, /*keep_zero_scale_adapters=*/true));
    REQUIRE(moe_bank.any_moe_exps() && moe_bank.any_moe_exps_staged());

    const int n_rows = 6;
    const std::vector<int32_t> h_exp = {0, 2, 1, 3, 0, 2};
    const std::vector<int32_t> h_tok = {0, 0, 1, 1, 2, 2};
    DevBuf<int32_t> d_exp(n_rows), d_tok(n_rows);
    d_exp.upload(h_exp);
    d_tok.upload(h_tok);

    // Up projection: BF16 [3, n_in] -> BF16 [n_rows, n_out]
    const std::vector<float> x_up_f = make_vals(3 * n_in, 0.0625f, 1110);
    const std::vector<float> y_up_f = make_vals(n_rows * n_out, 0.125f, 1111);
    std::vector<uint16_t> x_up_bf(x_up_f.size()), y_up_bf(y_up_f.size());
    for (std::size_t i = 0; i < x_up_f.size(); ++i) x_up_bf[i] = lora_f32_to_bf16(x_up_f[i]);
    for (std::size_t i = 0; i < y_up_f.size(); ++i) y_up_bf[i] = lora_f32_to_bf16(y_up_f[i]);
    DevBuf<uint16_t> dx_up(x_up_bf.size()), dy_up(y_up_bf.size());
    dx_up.upload(x_up_bf);
    dy_up.upload(y_up_bf);

    RoutedRows rr_up{d_exp.ptr, n_rows, 2, d_tok.ptr};
    cuda_check(moe_bank.apply_moe_bf16_to_bf16(0, LoraTarget::MoeUpExps, rr_up, dx_up.ptr, n_in,
                                               dy_up.ptr, n_out, stream),
               "apply_moe_bf16_to_bf16");
    stream.sync();
    const auto y_up_gpu = dy_up.download();
    const float sc_up = moe_ad.pair_effective_scale(up_p);
    for (int row = 0; row < n_rows; ++row) {
        const int e = h_exp[static_cast<std::size_t>(row)];
        const int t = h_tok[static_cast<std::size_t>(row)];
        std::vector<float> x_row(n_in), y_row(n_out);
        for (int i = 0; i < n_in; ++i) x_row[i] = lora_bf16_to_f32(x_up_bf[t * n_in + i]);
        for (int o = 0; o < n_out; ++o) y_row[o] = lora_bf16_to_f32(y_up_bf[row * n_out + o]);
        lora_apply_pair_cpu_f32(up_p, sc_up, e, x_row.data(), y_row.data());
        for (int o = 0; o < n_out; ++o) {
            const float gv = lora_bf16_to_f32(y_up_gpu[row * n_out + o]);
            const float ref_bf = lora_bf16_to_f32(lora_f32_to_bf16(y_row[o]));
            // BF16 output has 7 mantissa bits (1 ULP = ~0.0078125 * |val|).
            REQUIRE(std::fabs(gv - ref_bf) <= 1.0e-4f + 0.0085f * std::fabs(y_row[o]));
        }
    }

    // Down projection: BF16 [n_rows, n_out] -> F32 [n_rows, n_in]
    const std::vector<float> y_dn_init = make_vals(n_rows * n_in, 0.125f, 1112);
    DevBuf<float> dy_dn(y_dn_init.size());
    dy_dn.upload(y_dn_init);
    RoutedRows rr_dn{d_exp.ptr, n_rows, 1};
    cuda_check(moe_bank.apply_moe_bf16_to_f32(0, LoraTarget::MoeDownExps, rr_dn, dy_up.ptr, n_out,
                                              dy_dn.ptr, n_in, stream),
               "apply_moe_bf16_to_f32");
    stream.sync();
    const auto y_dn_gpu = dy_dn.download();
    const float sc_dn = moe_ad.pair_effective_scale(dn_p);
    for (int row = 0; row < n_rows; ++row) {
        const int e = h_exp[static_cast<std::size_t>(row)];
        std::vector<float> x_row(n_out), y_row(n_in);
        for (int i = 0; i < n_out; ++i) x_row[i] = lora_bf16_to_f32(y_up_gpu[row * n_out + i]);
        for (int o = 0; o < n_in; ++o) y_row[o] = y_dn_init[row * n_in + o];
        lora_apply_pair_cpu_f32(dn_p, sc_dn, e, x_row.data(), y_row.data());
        for (int o = 0; o < n_in; ++o) {
            REQUIRE(std::fabs(y_dn_gpu[row * n_in + o] - y_row[o]) < 1.0e-4f);
        }
    }
    std::printf("Phase 2C dynamic scales + BF16 3D MoE LoRA passed\n");
}

} // namespace

int main(int argc, char** argv) {
    int device_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&device_count);
    if (probe != cudaSuccess || device_count <= 0) {
        std::printf("lora_gpu_test: no CUDA device available (%s), skipping\n", cudaGetErrorString(probe));
        return 0;
    }

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prior-cuda-error") == 0) {
            test_prior_cuda_error();
            return 0;
        }
    }

    test_inactive_and_zero_scale();
    test_parity_matrix();
    test_routed_activation();
    test_routed(256, 8, 64, 32);
    test_routed(256, 8, 2048, 512);
    test_routed(512, 10, 2560, 640);
    test_bf16_and_f16_output_and_wide_targets();
    test_stacking_lanes_epilogue_and_cuda_graph();
    test_phase2c_dynamic_scales_and_bf16_moe();
    std::printf("lora_gpu_test: ALL CHECKS PASSED\n");
    return 0;
}
