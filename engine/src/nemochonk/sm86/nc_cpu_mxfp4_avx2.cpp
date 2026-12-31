// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA MXFP4 micro-kernels (ZERO static initializers).
// Compiled with -mavx2 -mfma -mf16c (or MSVC /arch:AVX2) and ONLY reached behind runtime CPUID nc_cpu_has_avx2().
#include "nc_cpu_mxfp4.hpp"

#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

static inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
static inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 s = _mm_add_ps(h, _mm_movehdup_ps(h));
    s = _mm_add_ss(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(s);
}
#endif

float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vscale = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_i8 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi_i8 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0_15  = _mm_unpacklo_epi8(lo_i8, hi_i8);
        const __m128i q16_31 = _mm_unpackhi_epi8(lo_i8, hi_i8);
        const float* xb = x + (b << 5);
        __m256 bacc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_15)), _mm256_loadu_ps(xb + 0));
        bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_15, 8))), _mm256_loadu_ps(xb + 8), bacc);
        bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16_31)), _mm256_loadu_ps(xb + 16), bacc);
        bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16_31, 8))), _mm256_loadu_ps(xb + 24), bacc);
        total_acc = _mm256_fmadd_ps(bacc, vscale, total_acc);
    }
    return hsum256_ps_avx2(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)n_blocks;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

}  // namespace strata::nemochonk

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace strata::nemochonk {
void pack_cpu_q8(const float* src, CpuQ8* dst, int n) noexcept {
    for(int b=0;b<n/32;b++,src+=32){
        __m256 hi=_mm256_setzero_ps(), x[4];
        for(int j=0;j<4;j++){
            x[j]=_mm256_loadu_ps(src+8*j);
            hi=_mm256_max_ps(hi,_mm256_andnot_ps(_mm256_set1_ps(-0.f),x[j]));
        }
        hi=_mm256_max_ps(hi,_mm256_permute2f128_ps(hi,hi,1));
        hi=_mm256_max_ps(hi,_mm256_permute_ps(hi,0x4e));
        hi=_mm256_max_ps(hi,_mm256_permute_ps(hi,0xb1));
        float m=_mm_cvtss_f32(_mm256_castps256_ps128(hi));
        dst[b].scale=m/127.f;
        auto inv=_mm256_set1_ps(m>1.e-30f?127.f/m:0.f);
        __m256i q[4];
        for(int j=0;j<4;j++)q[j]=_mm256_cvtps_epi32(_mm256_mul_ps(x[j],inv));
        auto v=_mm256_packs_epi16(_mm256_packs_epi32(q[0],q[1]),_mm256_packs_epi32(q[2],q[3]));
        v=_mm256_permutevar8x32_epi32(v,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].q),v);
    }
}

// Decode a packed row once for up to 8 activations. Each pair is bounded
// by 2*127*12, so the saturating vpmaddubsw cannot lose information.
template<int M>
static void dot_q8(const uint8_t* p,const uint8_t* s,const CpuQ8* const* x,
                   int count,int blocks,float* out) noexcept {
    const auto lut=_mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const auto mask=_mm256_set1_epi8(15);
    __m256 acc[M]={};
    for(int b=0;b<blocks;b++){
        // Each 0x00HL becomes 0x0H0L. Preserve the original dot lane and FMA order.
        auto raw=_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+b*16)));
        auto pair=_mm256_or_si256(raw,_mm256_slli_epi16(raw,4));
        auto w=_mm256_shuffle_epi8(lut,_mm256_and_si256(pair,mask));
        float scale=.5f*e8m0_to_f32_avx2(s[b]);
        for(int j=0;j<M;j++){
            if(j>=count)break;
            const auto& a=x[j][b];
            auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q));
            auto h=_mm256_maddubs_epi16(_mm256_abs_epi8(w),_mm256_sign_epi8(q,w));
            auto d=_mm256_madd_epi16(h,_mm256_set1_epi16(1));
            acc[j]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(d),_mm256_set1_ps(scale*a.scale),acc[j]);
        }
    }
    for(int j=0;j<count;j++)out[j]=hsum256_ps_avx2(acc[j]);
}
void dot_cpu_q8(const uint8_t* p,const uint8_t* s,const CpuQ8* const* x,
                int count,int blocks,float* out) noexcept {
    if(count==1)dot_q8<1>(p,s,x,1,blocks,out);
    else if(count==2)dot_q8<2>(p,s,x,2,blocks,out);
    else if(count==3)dot_q8<3>(p,s,x,3,blocks,out);
    else if(count==4)dot_q8<4>(p,s,x,4,blocks,out);
    else dot_q8<8>(p,s,x,count,blocks,out);
}

void dot_cpu_q8_4rows(const uint8_t* p_base, size_t p_stride,
                      const uint8_t* s_base, size_t s_stride,
                      const CpuQ8* x, int blocks, float out4[4]) noexcept {
    const auto lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const auto mask = _mm256_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const uint8_t* p0 = p_base, *p1 = p0 + p_stride, *p2 = p1 + p_stride, *p3 = p2 + p_stride;
    const uint8_t* s0 = s_base, *s1 = s0 + s_stride, *s2 = s1 + s_stride, *s3 = s2 + s_stride;
    for (int b = 0; b < blocks; ++b) {
        const auto& ax = x[b];
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ax.q));
        const float xsc = 0.5f * ax.scale;
        auto step_row = [&](const uint8_t* pr, uint8_t eb, __m256& acc) {
            if (eb == 0) return;
            const auto raw = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + b * 16)));
            const auto pair = _mm256_or_si256(raw, _mm256_slli_epi16(raw, 4));
            const auto w = _mm256_shuffle_epi8(lut, _mm256_and_si256(pair, mask));
            const auto h = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w));
            const auto d = _mm256_madd_epi16(h, ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(xsc * e8m0_to_f32_avx2(eb)), acc);
        };
        step_row(p0, s0[b], a0);
        step_row(p1, s1[b], a1);
        step_row(p2, s2[b], a2);
        step_row(p3, s3[b], a3);
    }
    out4[0] = hsum256_ps_avx2(a0);
    out4[1] = hsum256_ps_avx2(a1);
    out4[2] = hsum256_ps_avx2(a2);
    out4[3] = hsum256_ps_avx2(a3);
}

// Sparse-column W2ColBlockMXFP4 AVX2+FMA accumulator for one 32-column chunk.
// Each block is 2176 bytes: uint8_t scales[128], uint8_t cols[32][64].
// For each 64-row half, accumulates active columns in 8 YMM registers, then scales ONCE by 0.5*ue8m0.
void nc_mxfp4_w2col_chunk_avx2_impl(const uint8_t* w2_chunk_blocks, uint32_t nz_mask,
                                    const float h_weighted[8][32], int cnt, int H,
                                    float* const* out_ptrs) noexcept {
    if (nz_mask == 0u || cnt <= 0) return;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256 half_f = _mm256_set1_ps(0.5f);
    const int nr_cnt = H >> 7;
    constexpr size_t kBlkBytes = 2176;

    // Extract active column indices once for all nr_cnt blocks.
    int act_cols[32];
    int n_act = 0;
    uint32_t tmp_mask = nz_mask;
    while (tmp_mask != 0u) {
#if defined(_MSC_VER)
        unsigned long bit = 0;
        _BitScanForward(&bit, tmp_mask);
        int c = static_cast<int>(bit);
#else
        int c = __builtin_ctz(tmp_mask);
#endif
        act_cols[n_act++] = c;
        tmp_mask &= tmp_mask - 1u;
    }

    for (int nr = 0; nr < nr_cnt; ++nr) {
        const uint8_t* blk = w2_chunk_blocks + static_cast<size_t>(nr) * kBlkBytes;
        const uint8_t* scales = blk;
        const uint8_t* cols_base = blk + 128;

        // Decode 128 UE8M0 scales -> 0.5f * 2^(e-127) (0 if e == 0) into aligned L1 stack buffer.
        alignas(32) float sc[128];
        for (int r = 0; r < 128; r += 8) {
            __m128i e8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales + r));
            __m256i e32 = _mm256_cvtepu8_epi32(e8);
            __m256i bits = _mm256_slli_epi32(e32, 23);
            __m256 vf = _mm256_mul_ps(_mm256_castsi256_ps(bits), half_f);
            _mm256_store_ps(sc + r, vf);
        }

        if (cnt == 1) {
            float* dst = out_ptrs[0] + static_cast<size_t>(nr) * 128;
            for (int half = 0; half < 2; ++half) {
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                const int byte_off = half * 32;
                for (int k = 0; k < n_act; ++k) {
                    const int c = act_cols[k];
                    const float xv = h_weighted[0][c];
                    if (xv == 0.0f) continue;
                    const __m256 vx = _mm256_set1_ps(xv);
                    const uint8_t* col_p = cols_base + c * 64 + byte_off;

                    __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_p));
                    __m128i lo0 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw0, mask_lo));
                    __m128i hi0 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo));
                    __m128i q0 = _mm_unpacklo_epi8(lo0, hi0);
                    __m128i q1 = _mm_unpackhi_epi8(lo0, hi0);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vx, a0);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vx, a1);
                    a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vx, a2);
                    a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vx, a3);

                    __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_p + 16));
                    __m128i lo1 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw1, mask_lo));
                    __m128i hi1 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_lo));
                    __m128i q2 = _mm_unpacklo_epi8(lo1, hi1);
                    __m128i q3 = _mm_unpackhi_epi8(lo1, hi1);
                    a4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), vx, a4);
                    a5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8))), vx, a5);
                    a6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), vx, a6);
                    a7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8))), vx, a7);
                }
                const int r_off = half * 64;
                float* d = dst + r_off;
                const float* sp = sc + r_off;
                _mm256_storeu_ps(d + 0,  _mm256_fmadd_ps(a0, _mm256_load_ps(sp + 0),  _mm256_loadu_ps(d + 0)));
                _mm256_storeu_ps(d + 8,  _mm256_fmadd_ps(a1, _mm256_load_ps(sp + 8),  _mm256_loadu_ps(d + 8)));
                _mm256_storeu_ps(d + 16, _mm256_fmadd_ps(a2, _mm256_load_ps(sp + 16), _mm256_loadu_ps(d + 16)));
                _mm256_storeu_ps(d + 24, _mm256_fmadd_ps(a3, _mm256_load_ps(sp + 24), _mm256_loadu_ps(d + 24)));
                _mm256_storeu_ps(d + 32, _mm256_fmadd_ps(a4, _mm256_load_ps(sp + 32), _mm256_loadu_ps(d + 32)));
                _mm256_storeu_ps(d + 40, _mm256_fmadd_ps(a5, _mm256_load_ps(sp + 40), _mm256_loadu_ps(d + 40)));
                _mm256_storeu_ps(d + 48, _mm256_fmadd_ps(a6, _mm256_load_ps(sp + 48), _mm256_loadu_ps(d + 48)));
                _mm256_storeu_ps(d + 56, _mm256_fmadd_ps(a7, _mm256_load_ps(sp + 56), _mm256_loadu_ps(d + 56)));
            }
        } else {
            alignas(32) float acc[8][128];
            for (int m = 0; m < cnt; ++m) std::memset(acc[m], 0, 128 * sizeof(float));
            for (int k = 0; k < n_act; ++k) {
                const int c = act_cols[k];
                const uint8_t* col_p = cols_base + c * 64;
                for (int q = 0; q < 4; ++q) {
                    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_p + q * 16));
                    __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
                    __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
                    __m128i q0 = _mm_unpacklo_epi8(lo, hi);
                    __m128i q1 = _mm_unpackhi_epi8(lo, hi);
                    __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
                    __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
                    __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
                    __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
                    const int r_off = q * 32;
                    for (int m = 0; m < cnt; ++m) {
                        const float xv = h_weighted[m][c];
                        if (xv == 0.0f) continue;
                        const __m256 vx = _mm256_set1_ps(xv);
                        float* am = acc[m] + r_off;
                        _mm256_store_ps(am + 0,  _mm256_fmadd_ps(w0, vx, _mm256_load_ps(am + 0)));
                        _mm256_store_ps(am + 8,  _mm256_fmadd_ps(w1, vx, _mm256_load_ps(am + 8)));
                        _mm256_store_ps(am + 16, _mm256_fmadd_ps(w2, vx, _mm256_load_ps(am + 16)));
                        _mm256_store_ps(am + 24, _mm256_fmadd_ps(w3, vx, _mm256_load_ps(am + 24)));
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                float* d = out_ptrs[m] + static_cast<size_t>(nr) * 128;
                for (int r = 0; r < 128; r += 8) {
                    _mm256_storeu_ps(d + r, _mm256_fmadd_ps(_mm256_load_ps(acc[m] + r), _mm256_load_ps(sc + r), _mm256_loadu_ps(d + r)));
                }
            }
        }
    }
}
}
#endif
