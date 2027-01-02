// SPDX-License-Identifier: MIT
// Unit test for DS4_ATTN_MMA dispatch guards, fused vs unfused finish, sentinel FP32 output,
// and non-FP4 KV format fallbacks.
#include "ds4_kv_ops.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::ds4;

namespace {

void cuda_check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::abort();
    }
}

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::abort();
    }
}

template <typename T>
struct Buf {
    T* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) {
        cuda_check(cudaMallocManaged(&p, n * sizeof(T)));
        std::fill_n(p, n, T{});
    }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

static void fill_fp4_rows(uint8_t* dst, int rows, int d, std::mt19937& rng) {
    const size_t rb = kv_row_bytes(kKvFp4, d);
    std::uniform_int_distribution<int> nib(0, 255);
    std::uniform_int_distribution<int> sc(0x28, 0x3c);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t) r * rb;
        for (int i = 0; i < d / 2; ++i) row[i] = (uint8_t) nib(rng);
        for (int i = d / 2; i < (int) rb; ++i) row[i] = (uint8_t) sc(rng);
    }
}

static void run_case(int T, int gen, bool expect_mma, bool fuse_on, bool has_sm80) {
    constexpr int H = 32;
    constexpr int D = 512;
    constexpr int RD = 64;
    constexpr int WIN = 32;
    constexpr int NSEL = 16;
    constexpr int NCKV = 64;
    const float scale = 1.0f / std::sqrt((float) D);
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    std::mt19937 rng(1000u + (unsigned) T * 17u + (unsigned) gen);
    std::uniform_real_distribution<float> uq(-0.5f, 0.5f);

    const size_t n = (size_t) T * H * D;
    Buf<float> q(n);
    Buf<uint16_t> win((size_t) (WIN + T) * D);
    Buf<uint8_t> ckv((size_t) NCKV * kv_row_bytes(kKvFp4, D));
    Buf<int> sel((size_t) T * NSEL);
    Buf<float> sink(H);
    Buf<float> freqs(RD / 2);
    Buf<uint16_t> scr_rows((size_t) T * NSEL * D);
    Buf<float> out_ref(n);
    Buf<float> out_cand(n);
    Buf<float> out_unfused(n);
    Buf<uint16_t> o16_fused(n);

    for (size_t i = 0; i < n; ++i) q.p[i] = uq(rng);
    for (size_t i = 0; i < (size_t) (WIN + T) * D; ++i) win.p[i] = f32_to_bf16(uq(rng));
    fill_fp4_rows(ckv.p, NCKV, D, rng);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < NSEL; ++k) sel.p[t * NSEL + k] = (t * 3 + k) % NCKV;
    }
    for (int h = 0; h < H; ++h) sink.p[h] = -0.25f + 0.01f * h;
    for (int i = 0; i < RD / 2; ++i) freqs.p[i] = std::pow(10000.0f, -2.0f * (float) i / (float) RD);

    // Sentinel-fill outputs with NaN so any skipped write is caught immediately.
    std::fill_n(out_ref.p, n, qnan);
    std::fill_n(out_cand.p, n, qnan);
    std::fill_n(out_unfused.p, n, qnan);
    std::fill_n(o16_fused.p, n, (uint16_t) 0x7e00u);

    AttnRows ar{};
    ar.gen = gen;
    ar.p0 = 128;
    ar.win = WIN;
    ar.R = 4;
    ar.kcap = NSEL;
    for (int t = 0; t < T; ++t) {
        ar.nwin[t] = gen ? 0 : (WIN - 4);
        ar.nsel[t] = NSEL;
    }

    AttnScratch scr{};
    scr.rows = scr_rows.p;
    scr.cap = NSEL;
    scr.max_t = T;

    Finish fo{};
    fo.rd = RD;
    fo.pos = 128;
    fo.vpp = H;
    fo.freqs = freqs.p;
    fo.inverse = 1;
    fo.quant = 1;

    Finish fo_f16 = fo;
    fo_f16.dst = o16_fused.p;
    fo_f16.dst_stride = D;

    // 1. Scalar reference via heads_per_block = -1
    bool ref_done = true;
    cache::sparse_attn(q.p, win.p, ckv.p, sel.p, NSEL, ar, sink.p, H, D, T, scale, out_ref.p, 0,
                       kKvFp4, -1, &scr, &fo_f16, &ref_done);
    check(!ref_done, "scalar reference must not report fused finish");
    finish(out_ref.p, T * H, D, D, fo, 0);
    cuda_check(cudaDeviceSynchronize());

    // 2. Candidate path via heads_per_block = 0 with fused Finish
    bool cand_done = false;
    cache::sparse_attn(q.p, win.p, ckv.p, sel.p, NSEL, ar, sink.p, H, D, T, scale, out_cand.p, 0,
                       kKvFp4, 0, &scr, &fo_f16, &cand_done);
    if (!cand_done) {
        finish(out_cand.p, T * H, D, D, fo, 0);
    }
    cuda_check(cudaDeviceSynchronize());

    const bool mma_active = expect_mma && has_sm80;
    const bool expect_fused = mma_active && fuse_on;
    check(cand_done == expect_fused, "fin_done mismatch for T/gen/fuse case");

    if (!mma_active) {
        // Must be bit-exact in FP32 against scalar reference (especially a.gen==0 at T=8, 16!)
        size_t diffs = 0;
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(out_cand.p[i]), "non-finite value on scalar path");
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &out_cand.p[i], 4);
            std::memcpy(&b, &out_ref.p[i], 4);
            if (a != b) ++diffs;
        }
        std::fprintf(stderr, "ds4_attn_mma_test: T=%d gen=%d mma=0 fused=0 exact_diffs=%zu\n",
                     T, gen, diffs);
        check(diffs == 0, "non-MMA path must be bit-exact against scalar reference");
    } else if (!expect_fused) {
        // Unfused MMA (DS4_ATTN_MMA=1, DS4_ATTN_MMA_FUSE=0): must overwrite sentinel FP32 out_cand cleanly.
        float max_vs_scalar = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(out_cand.p[i]), "non-finite value on unfused MMA path (sentinel leaked?)");
            max_vs_scalar = std::max(max_vs_scalar, std::fabs(out_cand.p[i] - out_ref.p[i]));
        }
        std::fprintf(stderr, "ds4_attn_mma_test: T=%d gen=%d mma=1 fused=0 max|unfused-scalar|=%.6g\n",
                     T, gen, max_vs_scalar);
        check(max_vs_scalar <= 0.125f, "unfused MMA vs scalar diverged beyond FP8/BF16 tolerance");
    } else {
        // Fused MMA (DS4_ATTN_MMA=1, DS4_ATTN_MMA_FUSE=1): compare against fin==nullptr unfused MMA
        // (same path used when AttnOutA LoRA disables fusion) and against scalar reference.
        bool unfused_done = true;
        cache::sparse_attn(q.p, win.p, ckv.p, sel.p, NSEL, ar, sink.p, H, D, T, scale, out_unfused.p, 0,
                           kKvFp4, 0, &scr, nullptr, &unfused_done);
        check(!unfused_done, "unfused MMA (fin==nullptr) must not report fused finish");
        finish(out_unfused.p, T * H, D, D, fo, 0);
        cuda_check(cudaDeviceSynchronize());

        float max_fused_vs_unfused = 0.0f;
        float max_fused_vs_scalar = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float vf = f16_to_f32(o16_fused.p[i]);
            const float vu = out_unfused.p[i];
            const float vs = out_ref.p[i];
            check(std::isfinite(vf) && std::isfinite(vu), "non-finite value on MMA path");
            max_fused_vs_unfused = std::max(max_fused_vs_unfused, std::fabs(vf - vu));
            max_fused_vs_scalar = std::max(max_fused_vs_scalar, std::fabs(vf - vs));
        }
        std::fprintf(stderr,
                     "ds4_attn_mma_test: T=%d gen=%d mma=1 fused=1 max|fused-unfused|=%.6g max|fused-scalar|=%.6g\n",
                     T, gen, max_fused_vs_unfused, max_fused_vs_scalar);
        check(max_fused_vs_unfused <= 1e-3f, "fused vs separate finish diverged");
        check(max_fused_vs_scalar <= 0.125f, "MMA vs scalar diverged beyond FP8/BF16 tolerance");
    }
}

static void run_non_fp4_fallbacks() {
    constexpr int T = 8;
    constexpr int H = 32;
    constexpr int D = 512;
    constexpr int RD = 64;
    constexpr int WIN = 16;
    constexpr int NSEL = 8;
    constexpr int NCKV = 16;
    const float scale = 1.0f / std::sqrt((float) D);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const size_t n = (size_t) T * H * D;

    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> uq(-0.5f, 0.5f);

    Buf<float> q(n);
    Buf<uint16_t> win((size_t) (WIN + T) * D);
    Buf<float> raw_k((size_t) NCKV * D);
    Buf<uint8_t> ckv((size_t) NCKV * cache::kv_row_bytes(cache::kKvBf16, D));
    Buf<int> sel((size_t) T * NSEL);
    Buf<float> sink(H);
    Buf<float> freqs(RD / 2);
    Buf<float> out_cand(n);
    Buf<float> out_ref(n);
    Buf<uint16_t> o16(n);

    for (size_t i = 0; i < n; ++i) q.p[i] = uq(rng);
    for (size_t i = 0; i < (size_t) (WIN + T) * D; ++i) win.p[i] = f32_to_bf16(uq(rng));
    for (size_t i = 0; i < (size_t) NCKV * D; ++i) raw_k.p[i] = uq(rng);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < NSEL; ++k) sel.p[t * NSEL + k] = (t + k) % NCKV;
    }
    for (int h = 0; h < H; ++h) sink.p[h] = -0.2f + 0.01f * h;
    for (int i = 0; i < RD / 2; ++i) freqs.p[i] = std::pow(10000.0f, -2.0f * (float) i / (float) RD);

    AttnRows ar{};
    ar.gen = 1;
    ar.p0 = 64;
    ar.win = WIN;
    ar.R = 4;
    ar.kcap = NSEL;
    for (int t = 0; t < T; ++t) ar.nsel[t] = NSEL;

    Finish fo{};
    fo.rd = RD;
    fo.pos = 64;
    fo.vpp = H;
    fo.freqs = freqs.p;
    fo.inverse = 1;
    fo.quant = 1;
    fo.dst = o16.p;
    fo.dst_stride = D;

    const int fmts[] = {cache::kKvBf16, cache::kKvFp8, cache::kKvQ8, cache::kKvQ4, cache::kKvF16};
    for (int fmt : fmts) {
        // Pack real non-zero KV rows in this exact format via cache::finish
        Buf<float> kcopy((size_t) NCKV * D);
        std::memcpy(kcopy.p, raw_k.p, (size_t) NCKV * D * sizeof(float));
        Finish pk{};
        pk.quant = fmt;
        pk.pdst = ckv.p;
        pk.pdst_stride = cache::kv_row_bytes(fmt, D);
        cache::finish(kcopy.p, NCKV, D, D, pk, 0);

        std::fill_n(out_cand.p, n, qnan);
        std::fill_n(out_ref.p, n, qnan);

        bool fin_done = true;
        cache::sparse_attn(q.p, win.p, ckv.p, sel.p, NSEL, ar, sink.p, H, D, T, scale, out_cand.p, 0,
                           fmt, 0, nullptr, &fo, &fin_done);
        bool ref_done = true;
        cache::sparse_attn(q.p, win.p, ckv.p, sel.p, NSEL, ar, sink.p, H, D, T, scale, out_ref.p, 0,
                           fmt, -1, nullptr, nullptr, &ref_done);
        cuda_check(cudaDeviceSynchronize());

        check(!fin_done && !ref_done, "non-FP4 KV format must never report fused MMA finish");
        double abs_sum = 0.0;
        size_t diffs = 0;
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(out_cand.p[i]), "non-finite output on non-FP4 KV fallback");
            abs_sum += std::fabs((double) out_cand.p[i]);
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &out_cand.p[i], 4);
            std::memcpy(&b, &out_ref.p[i], 4);
            if (a != b) ++diffs;
        }
        check(abs_sum > 1.0, "non-FP4 KV fallback output unexpectedly near-zero");
        check(diffs == 0, "non-FP4 KV fallback output differed from scalar reference");
    }
    std::fprintf(stderr, "ds4_attn_mma_test: non-FP4 KV fallback value & parity check passed (5 formats)\n");
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "ds4_attn_mma_test: no CUDA device, skipping\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0));
    const bool has_sm80 = prop.major >= 8;
    const char* env = std::getenv("DS4_ATTN_MMA");
    const bool mma_on = env != nullptr && std::atoi(env) != 0;
    const char* fenv = std::getenv("DS4_ATTN_MMA_FUSE");
    const bool fuse_on = fenv == nullptr || std::atoi(fenv) != 0;

    // T=7: always scalar (few==true)
    run_case(7, 0, false, fuse_on, has_sm80);
    run_case(7, 1, false, fuse_on, has_sm80);
    // T=8 and T=16 with a.gen==0 (verify window): MUST stay scalar even with DS4_ATTN_MMA=1
    run_case(8, 0, false, fuse_on, has_sm80);
    run_case(16, 0, false, fuse_on, has_sm80);
    // T=8 and T=16 with a.gen==1 (generated prompt): MMA when DS4_ATTN_MMA=1 and sm >= 80
    run_case(8, 1, mma_on, fuse_on, has_sm80);
    run_case(16, 1, mma_on, fuse_on, has_sm80);
    // Non-FP4 KV formats: verify !fin_done, finite non-zero values, and exact parity with fallback
    run_non_fp4_fallbacks();

    std::fprintf(stderr, "ds4_attn_mma_test: ALL PASS (sm_%d%d, DS4_ATTN_MMA=%d, DS4_ATTN_MMA_FUSE=%d)\n",
                 prop.major, prop.minor, (int) mma_on, (int) fuse_on);
    return 0;
}
