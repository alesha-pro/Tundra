// engine/src/nemochonk/nc_cpu_mxfp4.cpp - Baseline-ISA CPU expert coordinator with runtime AVX2 / ARM64 NEON / scalar dispatch + Strata S_K gemm_sk_q8_1.
#include "nc_cpu_mxfp4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace strata::nemochonk {

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

bool nc_cpu_has_avx2() noexcept {
#if defined(NC_HAVE_AVX2_TU)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    bool osxsave = (regs[2] & (1 << 27)) != 0;
    bool avx     = (regs[2] & (1 << 28)) != 0;
    bool fma     = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
#else
    return false;
#endif
}

const char* active_mxfp4_cpu_isa() noexcept {
    if (nc_cpu_has_avx2()) return "avx2-fma";
#if defined(__aarch64__) || defined(_M_ARM64)
    return "neon";
#else
    return "scalar";
#endif
}

static inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

static inline float bf16_round_f32(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

static inline float clamped_relu2_scalar(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    c = bf16_round_f32(c);
    return c > 0.0f ? bf16_round_f32(c * c) : 0.0f;
}

static inline strata::quant::sk::SkCode fmt_to_sk(ExpertFmt f) noexcept {
    using strata::quant::sk::SkCode;
    if (f == ExpertFmt::S4_K) return SkCode::S4_K;
    if (f == ExpertFmt::S3_K) return SkCode::S3_K;
    return SkCode::S2_K;
}

static constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#if defined(__aarch64__) || defined(_M_ARM64)
static float mxfp4_dot_f32_neon(const uint8_t* packed_row, const uint8_t* scale_row,
                                const float* x, int K) noexcept {
    static constexpr int8_t kLut2x[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut = vld1q_s8(kLut2x);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    const int n_blocks = K >> 5;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float32x4_t vs = vdupq_n_f32(0.5f * e8m0_to_f32(e));
        const uint8x16_t raw = vld1q_u8(packed_row + (b << 4));
        const int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_lo));
        const int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int8x16x2_t zipped = vzipq_s8(lo, hi);
        const float* xb = x + (b << 5);
        auto accum16 = [&](int8x16_t q16, const float* xp) {
            int16x8_t s0 = vmovl_s8(vget_low_s8(q16));
            int16x8_t s1 = vmovl_s8(vget_high_s8(q16));
            float32x4_t b0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vld1q_f32(xp + 0));
            b0 = vmlaq_f32(b0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(xp + 4));
            float32x4_t b1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vld1q_f32(xp + 8));
            b1 = vmlaq_f32(b1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(xp + 12));
            acc0 = vmlaq_f32(acc0, b0, vs);
            acc1 = vmlaq_f32(acc1, b1, vs);
        };
        accum16(zipped.val[0], xb + 0);
        accum16(zipped.val[1], xb + 16);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

static float mxfp4_dot_f32_scalar(const uint8_t* packed_row, const uint8_t* scale_row,
                                  const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const float sc = e8m0_to_f32(scale_row[b]);
        if (sc == 0.0f) continue;
        float bacc = 0.0f;
        const uint8_t* pb = packed_row + (b << 4);
        const float* xb = x + (b << 5);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = pb[j];
            bacc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += bacc * sc;
    }
    return total;
}

float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        return nc_mxfp4_dot_f32_avx2_impl(packed_row, scale_row, x, K);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    return mxfp4_dot_f32_neon(packed_row, scale_row, x, K);
#else
    return mxfp4_dot_f32_scalar(packed_row, scale_row, x, K);
#endif
}

static inline void mxfp4_gemv_4rows(
    bool use_avx2,
    const uint8_t* packed_base, size_t packed_stride,
    const uint8_t* scale_base,  size_t scale_stride,
    const float* x, int K, float out4[4]) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_gemv_4rows_avx2_impl(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int r = 0; r < 4; ++r) {
        out4[r] = mxfp4_dot_f32_avx2(packed_base + (size_t)r * packed_stride,
                                     scale_base + (size_t)r * scale_stride, x, K);
    }
}

static inline void mxfp4_row_multi_tok(
    bool use_avx2,
    const uint8_t* packed_row, const uint8_t* scale_row,
    const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_row_multi_tok_avx2_impl(packed_row, scale_row, x_ptrs, cnt, K, out_m);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int m = 0; m < cnt; ++m) {
        out_m[m] = mxfp4_dot_f32_avx2(packed_row, scale_row, x_ptrs[m], K);
    }
}

static inline void mxfp4_w2col_chunk_accum(
    bool use_avx2,
    const uint8_t* w2_chunk_blocks, uint32_t nz_mask,
    const float h_weighted[8][32], int cnt, int H,
    float* const* out_ptrs) noexcept {
    if (nz_mask == 0u || cnt <= 0) return;
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_w2col_chunk_avx2_impl(w2_chunk_blocks, nz_mask, h_weighted, cnt, H, out_ptrs);
        return;
    }
#else
    (void)use_avx2;
#endif
    const int nr_cnt = H >> 7;
    constexpr size_t kBlkBytes = 2176;
    for (int nr = 0; nr < nr_cnt; ++nr) {
        const uint8_t* blk = w2_chunk_blocks + static_cast<size_t>(nr) * kBlkBytes;
        const uint8_t* scales = blk;
        const uint8_t* cols_base = blk + 128;
        float sc[128];
        for (int r = 0; r < 128; ++r) sc[r] = e8m0_to_f32(scales[r]);
        uint32_t mask = nz_mask;
        while (mask != 0u) {
            int c = 0;
            while (((mask >> c) & 1u) == 0u) ++c;
            mask &= ~(1u << c);
            const uint8_t* col_p = cols_base + c * 64;
            for (int m = 0; m < cnt; ++m) {
                const float xv = h_weighted[m][c];
                if (xv == 0.0f) continue;
                float* d = out_ptrs[m] + static_cast<size_t>(nr) * 128;
                for (int p = 0; p < 64; ++p) {
                    const uint8_t b = col_p[p];
                    d[2 * p + 0] += kE2M1Lut[b & 0x0Fu] * sc[2 * p + 0] * xv;
                    d[2 * p + 1] += kE2M1Lut[b >> 4]    * sc[2 * p + 1] * xv;
                }
            }
        }
    }
}

CpuMxfp4Pool::CpuMxfp4Pool(int num_threads, bool stable, bool q8) : stable_(stable), q8_(q8) {
    use_avx2_ = nc_cpu_has_avx2();
    if (num_threads <= 0) {
        int hc = static_cast<int>(std::thread::hardware_concurrency());
        num_threads_ = std::max(1, hc > 4 ? hc - 2 : hc);
    } else {
        num_threads_ = std::max(1, num_threads);
    }
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
    }
    async_thread_ = std::thread([this]() { async_loop(); });
}

CpuMxfp4Pool::~CpuMxfp4Pool() {
    wait_groups_async();
    stop_.store(true, std::memory_order_release);
    work_.ring();
    async_.ring();
    if (async_thread_.joinable()) async_thread_.join();
    for (auto& w : workers_) if (w.joinable()) w.join();
}

// Either ring() sees the sleeper, or the sleeper sees the new epoch before it sleeps: both sides write first and read
// after, in one order (seq_cst).
void CpuMxfp4Pool::Bell::ring() {
    epoch.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lock(mutex);
        wake.notify_all();
    }
}

uint64_t CpuMxfp4Pool::Bell::wait(uint64_t seen) {
    uint64_t cur;
    const auto start = std::chrono::steady_clock::now();
    do {
        for (int spin = 0; spin < 2000; ++spin) {
            if ((cur = epoch.load(std::memory_order_acquire)) != seen) return cur;
            cpu_relax();
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
    std::unique_lock<std::mutex> lock(mutex);
    sleeping.fetch_add(1, std::memory_order_seq_cst);
    wake.wait(lock, [&] { return (cur = epoch.load(std::memory_order_seq_cst)) != seen; });
    sleeping.fetch_sub(1, std::memory_order_relaxed);
    return cur;
}

void CpuMxfp4Pool::async_loop() {
    uint64_t seen = 0;
    while (true) {
        seen = async_.wait(seen);
        if (stop_.load(std::memory_order_acquire)) break;
        run_async();
    }
}

// The thread that gets here first runs the job: the coordinator, or the engine when it has nothing left to do but wait.
bool CpuMxfp4Pool::run_async() {
    if (!async_free_.exchange(false, std::memory_order_acq_rel)) return false;
    run_groups(async_groups_, async_n_groups_, async_latent_all_, async_out_,
               async_n_tokens_, async_latent_dim_, async_inter_dim_, async_clamp_,
               async_lora_active_ ? &async_lora_ : nullptr);
    async_done_.store(true, std::memory_order_release);
    return true;
}

void CpuMxfp4Pool::start_groups_async(const CpuExpertGroup* groups, int n_groups,
                                      const float* latent_in_all, float* out_accum, int n_tokens,
                                      int latent_dim, int inter_dim, float clamp_scale,
                                      const CpuLoraMoeView* lora) {
    if (n_groups <= 0) {
        async_done_.store(true, std::memory_order_release);
        return;
    }
    async_groups_ = groups;
    async_n_groups_ = n_groups;
    async_latent_all_ = latent_in_all;
    async_out_ = out_accum;
    async_n_tokens_ = n_tokens;
    async_latent_dim_ = latent_dim;
    async_inter_dim_ = inter_dim;
    async_clamp_ = clamp_scale;
    if (lora && (lora->apply_up || lora->apply_down)) {
        async_lora_ = *lora;
        async_lora_active_ = true;
    } else {
        async_lora_ = CpuLoraMoeView{};
        async_lora_active_ = false;
    }
    async_done_.store(false, std::memory_order_release);
    async_free_.store(true, std::memory_order_release);
    async_.ring();
}

void CpuMxfp4Pool::wait_groups_async() {
    if (run_async()) return;
    while (!async_done_.load(std::memory_order_acquire)) {
        for (int spin = 0; spin < 1000; ++spin) {
            if (async_done_.load(std::memory_order_acquire)) return;
            cpu_relax();
        }
        std::this_thread::yield();
    }
}

void CpuMxfp4Pool::worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
        seen = work_.wait(seen);
        if (stop_.load(std::memory_order_acquire)) break;
        // Too late for this job: the others did the work and nobody waits for this thread.
        if (!(inside_.fetch_add(2, std::memory_order_acquire) & 1)) run_single_range(tid);
        inside_.fetch_sub(2, std::memory_order_release);
    }
}

void CpuMxfp4Pool::run_single_range(int tid) {
    const int p = phase_.load(std::memory_order_relaxed);
    const int n_groups = cur_n_groups_;
    const int H = cur_latent_dim_;
    const int I = cur_inter_dim_;
    const size_t w1_pstride = static_cast<size_t>(H >> 1);
    const size_t w1_sstride = static_cast<size_t>(H >> 5);
    const size_t w2_pstride = static_cast<size_t>(I >> 1);
    const size_t w2_sstride = static_cast<size_t>(I >> 5);
    const size_t q8_per_H = static_cast<size_t>(H >> 6);
    const size_t q8_per_I = static_cast<size_t>(I >> 6);

    if (p == 2) {
        // Fused single-barrier W1 + clamped ReLU^2 + sparse W2ColBlockMXFP4!
        // Zero intermediate RAM traffic, skips ~90% zero W2 columns!
        constexpr size_t kBlkBytes = 2176;
        const size_t nr_cnt = static_cast<size_t>(H >> 7);
        const size_t w2_chunk_stride = nr_cnt * kBlkBytes;
        const int n_chunks = I >> 5;

        float* my_out = nullptr;
        if (!stable_) {
            const size_t span = static_cast<size_t>(cur_n_tokens_) * H;
            my_out = tls_out_.data() + static_cast<size_t>(tid) * span;
            // A thread can enter the same job twice. The second time it must keep what it wrote.
            if (!tls_used_[static_cast<size_t>(tid)]) std::memset(my_out, 0, span * sizeof(float));
            tls_used_[static_cast<size_t>(tid)] = 1;
        }

        const int slices = stable_ ? cur_slices_ : ((n_chunks + 3) / 4);
        const int chunks_per_task = (n_chunks + slices - 1) / slices;
        const int tasks_per_grp = slices;
        const int total_work = n_groups * tasks_per_grp;

        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            const int g_i = w / tasks_per_grp;
            const int s_i = w % tasks_per_grp;
            const int cb0 = s_i * chunks_per_task;
            const int cb1 = std::min(cb0 + chunks_per_task, n_chunks);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

            float* out_ptrs[8];
            const float* x_ptrs[8];
            for (int m = 0; m < cnt; ++m) {
                x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                out_ptrs[m] = stable_
                    ? (partial_.data() + static_cast<size_t>((ioff + m) * cur_slices_ + s_i) * H)
                    : (my_out + static_cast<size_t>(grp.token_idx[m]) * H);
            }
#if defined(NC_HAVE_AVX2_TU)
            const CpuQ8* qx_ptrs[8] = {};
            if (use_q8_) {
                for (int m = 0; m < cnt; ++m) qx_ptrs[m] = q8_input_.data() + static_cast<size_t>(grp.token_idx[m]) * (H / 32);
            }
#endif
            for (int cb = cb0; cb < cb1; ++cb) {
                const int r_base = cb << 5;
                float h_w[8][32];
                uint32_t nz_mask = 0u;
#if defined(NC_HAVE_AVX2_TU)
                if (use_q8_) {
                    if (cnt == 1) {
                        const float wt = grp.weight[0];
                        for (int c = 0; c < 32; c += 4) {
                            const int r = r_base + c;
                            float o4[4];
                            dot_cpu_q8_4rows(
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                                qx_ptrs[0], H / 32, o4);
                            for (int j = 0; j < 4; ++j) {
                                float a = clamped_relu2_scalar(o4[j], cur_clamp_);
                                h_w[0][c + j] = a * wt;
                                if (a != 0.0f) nz_mask |= (1u << (c + j));
                            }
                        }
                    } else {
                        for (int c = 0; c < 32; ++c) {
                            const int r = r_base + c;
                            float om[8];
                            dot_cpu_q8(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                       grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                                       qx_ptrs, cnt, H / 32, om);
                            bool any = false;
                            for (int m = 0; m < cnt; ++m) {
                                float a = clamped_relu2_scalar(om[m], cur_clamp_);
                                h_w[m][c] = a * grp.weight[m];
                                if (a != 0.0f) any = true;
                            }
                            if (any) nz_mask |= (1u << c);
                        }
                    }
                } else
#endif
                if (cnt == 1) {
                    const float wt = grp.weight[0];
                    for (int c = 0; c < 32; c += 4) {
                        const int r = r_base + c;
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x_ptrs[0], H, o4);
                        for (int j = 0; j < 4; ++j) {
                            float a = clamped_relu2_scalar(o4[j], cur_clamp_);
                            h_w[0][c + j] = a * wt;
                            if (a != 0.0f) nz_mask |= (1u << (c + j));
                        }
                    }
                } else {
                    for (int c = 0; c < 32; ++c) {
                        const int r = r_base + c;
                        float om[8];
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                            x_ptrs, cnt, H, om);
                        bool any = false;
                        for (int m = 0; m < cnt; ++m) {
                            float a = clamped_relu2_scalar(om[m], cur_clamp_);
                            h_w[m][c] = a * grp.weight[m];
                            if (a != 0.0f) any = true;
                        }
                        if (any) nz_mask |= (1u << c);
                    }
                }

                if (nz_mask != 0u) {
                    mxfp4_w2col_chunk_accum(
                        use_avx2_,
                        grp.w2_packed + static_cast<size_t>(cb) * w2_chunk_stride,
                        nz_mask, h_w, cnt, H, out_ptrs);
                }
            }
        }
        return;
    }

    if (p == 0) {
        constexpr int TILE = 64;
        const int tiles_per_grp = (I + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qx_grp;
        std::vector<float> sk_tile_out;
        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, I);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

#if defined(NC_HAVE_AVX2_TU)
            if(use_q8_){
                const CpuQ8* x[8];
                for(int j=0;j<cnt;j++)x[j]=q8_input_.data()+grp.token_idx[j]*(H/32);
                for(int r=r0;r<r1;r++){
                    float y[8];
                    dot_cpu_q8(grp.w1_packed+r*w1_pstride,grp.w1_scale+r*w1_sstride,x,cnt,H/32,y);
                    for(int j=0;j<cnt;j++)inter_buf_[size_t(ioff+j)*I+r]=clamped_relu2_scalar(y[j],cur_clamp_);
                }
                for(int j=0;j<cnt;j++){
                    size_t k=size_t(ioff+j)*I+r0;
                    pack_cpu_q8(inter_buf_.data()+k,q8_inter_.data()+k/32,r1-r0);
                }
                continue;
            }
#endif
            const bool defer_act = cur_lora_active_ && (cur_lora_.apply_up != nullptr);
            auto act_or_raw = [&](float v) noexcept {
                return defer_act ? v : clamped_relu2_scalar(v, cur_clamp_);
            };
            if (grp.fmt == ExpertFmt::MXFP4) {
                if (cnt == 1) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x, H, o4);
                        dst[r + 0] = act_or_raw(o4[0]);
                        dst[r + 1] = act_or_raw(o4[1]);
                        dst[r + 2] = act_or_raw(o4[2]);
                        dst[r + 3] = act_or_raw(o4[3]);
                    }
                    for (; r < r1; ++r) {
                        dst[r] = act_or_raw(
                            mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                               grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, x, H));
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                            x_ptrs, cnt, H, om);
                        for (int m = 0; m < cnt; ++m) {
                            inter_buf_[static_cast<size_t>(ioff + m) * I + r] = act_or_raw(om[m]);
                        }
                    }
                }
            } else {
                // Strata native S4_K / S3_K / S2_K with fwht64 + Q8_1_G64 (uses multi-token gemm_sk_q8_1 for cnt>1!)
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(H / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    const auto* qx = sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * q8_per_H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w1_packed + static_cast<size_t>(r) * row_bytes, code, qx, static_cast<size_t>(H));
                        dst[r] = act_or_raw(v);
                    }
                } else {
                    qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                    for (int m = 0; m < cnt; ++m) {
                        std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                    sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * q8_per_H,
                                    q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                    }
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qx_grp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        for (int j = 0; j < nrows; ++j) dst[j] = act_or_raw(src[j]);
                    }
                }
            }
        }
    } else {
        constexpr int TILE = 32;
        const int tiles_per_grp = (H + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        float* my_out = nullptr;
        if (!stable_) {
            size_t span = static_cast<size_t>(cur_n_tokens_) * H;
            my_out = tls_out_.data() + static_cast<size_t>(tid) * span;
            // A thread can enter the same job twice. The second time it must keep what it wrote.
            if (!tls_used_[static_cast<size_t>(tid)]) std::memset(my_out, 0, span * sizeof(float));
            tls_used_[static_cast<size_t>(tid)] = 1;
        }

        std::vector<float> rot_tmp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qi_tmp;
        std::vector<float> sk_tile_out;
        int cached_sk_grp = -1;

        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, H);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

#if defined(NC_HAVE_AVX2_TU)
            if(use_q8_){
                const CpuQ8* x[8];
                for(int j=0;j<cnt;j++)x[j]=q8_inter_.data()+size_t(ioff+j)*(I/32);
                for(int r=r0;r<r1;r++){
                    float y[8];
                    dot_cpu_q8(grp.w2_packed+r*w2_pstride,grp.w2_scale+r*w2_sstride,x,cnt,I/32,y);
                    for(int j=0;j<cnt;j++)partial_[size_t(ioff+j)*H+r]=y[j]*grp.weight[j];
                }
                continue;
            }
#endif
            if (grp.fmt == ExpertFmt::MXFP4) {
                if (cnt == 1) {
                    const float* x = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    float* dst = stable_ ? partial_.data()+size_t(ioff)*H : my_out + size_t(grp.token_idx[0])*H;
                    const float wt = grp.weight[0];
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                    for (; r < r1; ++r) {
                        dst[r] += mxfp4_dot_f32_avx2(
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, x, I) * wt;
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                            x_ptrs, cnt, I, om);
                        for (int m = 0; m < cnt; ++m) {
                            (stable_ ? partial_[size_t(ioff+m)*H+r] : my_out[size_t(grp.token_idx[m])*H+r]) += om[m] * grp.weight[m];
                        }
                    }
                }
            } else {
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(I / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                if (cached_sk_grp != g_i) {
                    rot_tmp.resize(static_cast<size_t>(I));
                    qi_tmp.resize(static_cast<size_t>(cnt) * q8_per_I);
                    for (int m = 0; m < cnt; ++m) {
                        const float* xm = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                        strata::quant::sk::fwht64_f32(xm, rot_tmp.data(), static_cast<size_t>(I));
                        strata::quant::sk::quantize_q8_1_g64(rot_tmp.data(), qi_tmp.data() + static_cast<size_t>(m) * q8_per_I, static_cast<size_t>(I));
                    }
                    cached_sk_grp = g_i;
                }
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    float* dst = stable_ ? partial_.data()+size_t(ioff)*H : my_out + size_t(grp.token_idx[0])*H;
                    const float wt = grp.weight[0];
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w2_packed + static_cast<size_t>(r) * row_bytes, code, qi_tmp.data(), static_cast<size_t>(I));
                        dst[r] += v * wt;
                    }
                } else {
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qi_tmp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = (stable_ ? partial_.data()+size_t(ioff+m)*H : my_out+size_t(grp.token_idx[m])*H)+r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        const float wt = grp.weight[m];
                        for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                    }
                }
            }
        }
    }
}

void CpuMxfp4Pool::run_groups(const CpuExpertGroup* groups, int n_groups,
                              const float* latent_in_all, float* out_accum, int n_tokens,
                              int latent_dim, int inter_dim, float clamp_scale,
                              const CpuLoraMoeView* lora) {
    if (n_groups <= 0) return;
    cur_groups_ = groups;
    cur_n_groups_ = n_groups;
    cur_latent_all_ = latent_in_all;
    cur_out_ = out_accum;
    cur_n_tokens_ = n_tokens;
    cur_latent_dim_ = latent_dim;
    cur_inter_dim_ = inter_dim;
    cur_clamp_ = clamp_scale;
    if (lora && (lora->apply_up || lora->apply_down)) {
        cur_lora_ = *lora;
        cur_lora_active_ = true;
    } else {
        cur_lora_ = CpuLoraMoeView{};
        cur_lora_active_ = false;
    }

    grp_inter_off_.resize(static_cast<size_t>(n_groups));
    int total_toks = 0;
    has_sk_groups_ = false;
    bool all_w2_col = !cur_lora_active_ && (latent_dim % 128 == 0) && (inter_dim % 32 == 0);
    for (int g = 0; g < n_groups; ++g) {
        grp_inter_off_[static_cast<size_t>(g)] = total_toks;
        total_toks += groups[g].count;
        if (groups[g].fmt != ExpertFmt::MXFP4) {
            has_sk_groups_ = true;
            all_w2_col = false;
        } else if (!groups[g].w2_col_blocked) {
            all_w2_col = false;
        }
    }

    const size_t need_tls = static_cast<size_t>(num_threads_) * static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (!stable_ && tls_out_.size() < need_tls) tls_out_.resize(need_tls);
    tls_used_.assign(static_cast<size_t>(num_threads_), 0);

    auto run_phase = [&](int ph) {
        phase_.store(ph, std::memory_order_relaxed);
        next_work_.store(0, std::memory_order_relaxed);
        inside_.fetch_and(~1, std::memory_order_release);
        if (num_threads_ > 1) work_.ring();
        run_single_range(0);
        // No work is left to hand out. Wait only for the threads that took some.
        inside_.fetch_or(1, std::memory_order_relaxed);
        int spins = 0;
        while (inside_.load(std::memory_order_acquire) != 1) {
            if (++spins < 256) cpu_relax();
            else {
                spins = 0;
                std::this_thread::yield();
            }
        }
    };

    if (all_w2_col) {
#if defined(NC_HAVE_AVX2_TU)
        use_q8_ = q8_ && use_avx2_ && !(latent_dim % 32);
        if (use_q8_) {
            q8_input_.resize(static_cast<size_t>(n_tokens) * (latent_dim / 32));
            pack_cpu_q8(latent_in_all, q8_input_.data(), n_tokens * latent_dim);
        }
#endif
        const int n_chunks = inter_dim >> 5;
        int slices = 1;
        if (stable_ && n_groups > 0) {
            // Thread-count-independent deterministic chunk slicing: gives 32..64 tasks
            // across all cores while keeping bit-identical reduction order for any --cpu-threads.
            if (n_groups <= 2) slices = 16;
            else if (n_groups <= 6) slices = 8;
            else if (n_groups <= 14) slices = 4;
            else if (n_groups <= 30) slices = 2;
            while (slices > 1 && (n_chunks % slices) != 0) slices >>= 1;
        }
        cur_slices_ = slices;
        if (stable_) partial_.assign(static_cast<size_t>(total_toks) * static_cast<size_t>(slices) * latent_dim, 0.0f);
        run_phase(2);
        if (stable_) {
            for (int g = 0; g < n_groups; ++g) {
                for (int j = 0; j < groups[g].count; ++j) {
                    float* dst = out_accum + static_cast<size_t>(groups[g].token_idx[j]) * latent_dim;
                    const size_t base = static_cast<size_t>(grp_inter_off_[g] + j) * static_cast<size_t>(slices);
                    for (int s = 0; s < slices; ++s) {
                        const float* src = partial_.data() + (base + static_cast<size_t>(s)) * latent_dim;
                        for (int h = 0; h < latent_dim; ++h) dst[h] += src[h];
                    }
                }
            }
            return;
        }
        const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
        for (int t = 0; t < num_threads_; ++t) {
            if (!tls_used_[static_cast<size_t>(t)]) continue;
            const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
            for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
        }
        return;
    }

    if (has_sk_groups_) {
        const size_t q8_per_H = static_cast<size_t>(latent_dim >> 6);
        sk_x_q8_.resize(static_cast<size_t>(n_tokens) * q8_per_H);
        std::vector<float> rot(static_cast<size_t>(latent_dim));
        for (int t = 0; t < n_tokens; ++t) {
            strata::quant::sk::fwht64_f32(latent_in_all + static_cast<size_t>(t) * latent_dim, rot.data(), static_cast<size_t>(latent_dim));
            strata::quant::sk::quantize_q8_1_g64(rot.data(), sk_x_q8_.data() + static_cast<size_t>(t) * q8_per_H, static_cast<size_t>(latent_dim));
        }
    }

    const size_t need_inter = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_dim);
    if (inter_buf_.size() < need_inter) inter_buf_.resize(need_inter);

#if defined(NC_HAVE_AVX2_TU)
    use_q8_ = !cur_lora_active_ && stable_ && q8_ && use_avx2_ && !has_sk_groups_ && !(latent_dim%32) && !(inter_dim%32);
    if(use_q8_){
        q8_input_.resize(size_t(n_tokens)*latent_dim/32);
        if(q8_inter_.size()<need_inter/32)q8_inter_.resize(need_inter/32);
        pack_cpu_q8(latent_in_all,q8_input_.data(),n_tokens*latent_dim);
    }
#endif

    // The Q8 down projection writes every element, unlike the additive float paths.
    if(use_q8_){
        size_t n=size_t(total_toks)*latent_dim;
        if(partial_.size()<n)partial_.resize(n);
    }else if(stable_) partial_.assign(size_t(total_toks)*latent_dim,0.f);
    run_phase(0);
    if (cur_lora_active_ && cur_lora_.apply_up) {
        for (int g = 0; g < n_groups; ++g) {
            const auto& grp = groups[g];
            const int ioff = grp_inter_off_[g];
            for (int m = 0; m < grp.count; ++m) {
                const float* x = latent_in_all + static_cast<size_t>(grp.token_idx[m]) * latent_dim;
                float* y = inter_buf_.data() + static_cast<size_t>(ioff + m) * inter_dim;
                if (grp.expert_id >= 0) {
                    cur_lora_.apply_up(cur_lora_.ctx, grp.expert_id, x, latent_dim, y, inter_dim);
                }
                for (int r = 0; r < inter_dim; ++r) {
                    y[r] = clamped_relu2_scalar(y[r], clamp_scale);
                }
            }
        }
    }
    run_phase(1);
    auto apply_down_lora = [&]() {
        if (!cur_lora_active_ || !cur_lora_.apply_down) return;
        std::vector<float> delta(static_cast<size_t>(latent_dim));
        for (int g = 0; g < n_groups; ++g) {
            const auto& grp = groups[g];
            if (grp.expert_id < 0) continue;
            const int ioff = grp_inter_off_[g];
            for (int m = 0; m < grp.count; ++m) {
                std::fill(delta.begin(), delta.end(), 0.0f);
                const float* x = inter_buf_.data() + static_cast<size_t>(ioff + m) * inter_dim;
                cur_lora_.apply_down(cur_lora_.ctx, grp.expert_id, x, inter_dim, delta.data(), latent_dim);
                float* dst = out_accum + static_cast<size_t>(grp.token_idx[m]) * latent_dim;
                const float wt = grp.weight[m];
                for (int h = 0; h < latent_dim; ++h) {
                    dst[h] += delta[static_cast<size_t>(h)] * wt;
                }
            }
        }
    };
    if(stable_){
        for(int g=0;g<n_groups;g++) for(int j=0;j<groups[g].count;j++){
            auto dst=out_accum+size_t(groups[g].token_idx[j])*latent_dim;
            auto src=partial_.data()+size_t(grp_inter_off_[g]+j)*latent_dim;
            for(int h=0;h<latent_dim;h++) dst[h]+=src[h];
        }
        apply_down_lora();
        return;
    }

    const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    for (int t = 0; t < num_threads_; ++t) {
        if (!tls_used_[static_cast<size_t>(t)]) continue;
        const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
        for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
    }
    apply_down_lora();
}

void CpuMxfp4Pool::run_tasks(const CpuExpertTask* tasks, int n_tasks,
                             float* out_accum, int n_tokens,
                             int latent_dim, int inter_dim, float clamp_scale) {
    if (n_tasks <= 0) return;
    std::vector<CpuExpertGroup> grps(static_cast<size_t>(n_tasks));
    std::vector<float> lat(static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim), 0.0f);
    for (int i = 0; i < n_tasks; ++i) {
        std::memcpy(lat.data() + static_cast<size_t>(tasks[i].token_idx) * latent_dim, tasks[i].latent_in, static_cast<size_t>(latent_dim) * 4);
        grps[static_cast<size_t>(i)].fmt = ExpertFmt::MXFP4;
        grps[static_cast<size_t>(i)].w1_packed = tasks[i].w1_packed;
        grps[static_cast<size_t>(i)].w1_scale  = tasks[i].w1_scale;
        grps[static_cast<size_t>(i)].w2_packed = tasks[i].w2_packed;
        grps[static_cast<size_t>(i)].w2_scale  = tasks[i].w2_scale;
        grps[static_cast<size_t>(i)].count = 1;
        grps[static_cast<size_t>(i)].token_idx[0] = tasks[i].token_idx;
        grps[static_cast<size_t>(i)].weight[0] = tasks[i].weight;
    }
    run_groups(grps.data(), n_tasks, lat.data(), out_accum, n_tokens, latent_dim, inter_dim, clamp_scale);
}

}  // namespace strata::nemochonk
