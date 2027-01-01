// Grouped IQ verify. MIT, Peasant Smith and the Project Maya contributors,
// Niko1221 and the Strata contributors. See docs/AMPERE_HARVEST_ATTRIBUTION.md.
// Included inside strata::ink. Uses Strata's existing signed-byte grids and sorted routes.
#pragma once
namespace verify_iq {
constexpr int kIQ1_S=19, kIQ1_M=29, kIQ2_XXS=16, kIQ2_XS=17, kIQ2_S=22, kIQ3_XXS=18, kIQ3_S=21;
__device__ __forceinline__ unsigned iq_signs8(unsigned i) { return kInkKsignsIq2[i]; }
__device__ __forceinline__ unsigned iq1_grid(unsigned i) {
    uint64_t g=kInkIq1SGrid[i];
    return __vadd4((unsigned)g,0x01010101u) | (__vadd4((unsigned)(g>>32),0x01010101u)<<4);
}
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ uint32_t h2_mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t h2_sub(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t h2_add(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}
__device__ __forceinline__ uint32_t iq4nl_lut4(uint32_t w, bool hi) {
    const uint32_t t = (hi ? (w >> 4) : w) & 0x0F0F0F0Fu;
    const uint32_t x = t | (t >> 4);
    const uint32_t sel = (x & 0xFFu) | ((x >> 8) & 0xFF00u);
    const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    const uint32_t lo = __byte_perm(T0, T1, sel & 0x7777u), hv = __byte_perm(T2, T3, sel & 0x7777u);
    const uint32_t m = ((t >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~m) | (hv & m);
}
__device__ __forceinline__ uint32_t q8_pair(uint32_t w) {
    const uint32_t u = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140);
    return h2_sub(u, 0x64806480u);
}
__global__ void f16_limbs_rows_kernel(const float* __restrict__ x, int T, int C, uint16_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int t = i / C, c = i % C;
    const uint16_t hi = f2h(x[i]);
    out[(size_t) t * 2 * C + c] = hi, out[(size_t) t * 2 * C + C + c] = f2h(x[i] - h2f(hi));
}
__device__ __forceinline__ uint32_t ld2_a2(const uint8_t* p) {
    return (uint32_t) __ldg((const uint16_t*) p);
}
__device__ __forceinline__ uint32_t ld4_a2(const uint8_t* p) {
    const uint16_t* q = (const uint16_t*) p;
    return (uint32_t) __ldg(q) | ((uint32_t) __ldg(q + 1) << 16);
}
__device__ __forceinline__ uint32_t q8_pair_hi(uint32_t w) {
    const uint32_t u = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4342);
    return h2_sub(u, 0x64806480u);
}
__device__ __forceinline__ void u8x8_sg_h2(uint32_t g_lo, uint32_t g_hi, uint32_t sg,
                                           uint32_t& h01, uint32_t& h23, uint32_t& h45, uint32_t& h67) {
    h01 = h2_sub(__byte_perm(g_lo, 0x64646464u, 0x4140u), 0x64006400u) ^ ((sg * 0x40008000u) & 0x80008000u);
    h23 = h2_sub(__byte_perm(g_lo, 0x64646464u, 0x4342u), 0x64006400u) ^ ((sg * 0x10002000u) & 0x80008000u);
    h45 = h2_sub(__byte_perm(g_hi, 0x64646464u, 0x4140u), 0x64006400u) ^ ((sg * 0x04000800u) & 0x80008000u);
    h67 = h2_sub(__byte_perm(g_hi, 0x64646464u, 0x4342u), 0x64006400u) ^ ((sg * 0x01000200u) & 0x80008000u);
}
__device__ __forceinline__ uint32_t u8_to_h2(uint32_t u) {
    return h2_sub(__byte_perm(u, 0x64646464u, 0x4040u), 0x64006400u);
}
__device__ __forceinline__ void iq1_n4_h2(uint32_t n4, uint32_t delta_h2, uint32_t& h01, uint32_t& h23) {
    h01 = h2_add(h2_sub(__byte_perm(n4, 0x64646464u, 0x4140u), 0x64016401u), delta_h2);
    h23 = h2_add(h2_sub(__byte_perm(n4, 0x64646464u, 0x4342u), 0x64016401u), delta_h2);
}
// Q2_0: two 2-bit codes in bits [1:0] and [3:2] of w (0..3 -> -1, 0, +1, +2) as exact FP16x2
__device__ __forceinline__ uint32_t q2_pair_h2(uint32_t w) {
    const uint32_t sel = 0x0404u | ((w & 3u) << 4) | ((w & 12u) << 10);
    return __byte_perm(0x403C00BCu, 0u, sel);
}
__device__ __forceinline__ uint32_t qshfl(uint32_t v, int src_t) {
    return __shfl_sync(0xffffffffu, v, (threadIdx.x & 28) | src_t);
}
__device__ __forceinline__ float iq1m_d_u2(uint2 sc) {
    const uint16_t db = (uint16_t) (((sc.x >> 12) & 0xFu) | ((sc.x >> 24) & 0xF0u) |
                                    ((sc.y >> 4) & 0xF00u) | ((sc.y >> 16) & 0xF000u));
    return h2f(db);
}

// Whole 256-value super-block per warp (ib = 0..7): loads d / qh / scales once per 256 weights instead of 8x,
// runs all 8 sub-blocks (16 mma16816 per tile), and scales by d once at the end.  Shared between T=1 and T=2..8
// T=1 has no missing input rows. Use both FP16 limbs without a group predicate.
template <int TY>
__host__ __device__ constexpr size_t iq_gu_block_bytes() {
    if constexpr (TY == kIQ1_S) return 50;
    else if constexpr (TY == kIQ1_M) return 56;
    else if constexpr (TY == kIQ2_XXS) return 66;
    else if constexpr (TY == kIQ2_XS) return 74;
    else if constexpr (TY == kIQ2_S) return 82;
    else if constexpr (TY == kIQ3_XXS) return 98;
    else return 110;   // kIQ3_S
}

template <int TY, int NT, bool CHECK_X>
__device__ __forceinline__ void iq_superblock_mma(const uint8_t* pa, const uint8_t* pb, const uint4* const (&xp)[NT],
                                                  const bool (&x_ok)[NT], int blk, int n_mem, int t, float (&v)[NT][4]) {
    float bs[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) bs[j][0] = bs[j][1] = bs[j][2] = bs[j][3] = 0.0f;
    float da, db;
    if constexpr (TY == kIQ1_S) {
        da = h2f((uint16_t) ld2_a2(pa)), db = h2f((uint16_t) ld2_a2(pb));
        const uint32_t qa0 = ld4_a2(pa + 2 + 8 * t), qa1 = ld4_a2(pa + 6 + 8 * t);
        const uint32_t qb0 = ld4_a2(pb + 2 + 8 * t), qb1 = ld4_a2(pb + 6 + 8 * t);
        const uint32_t qha = ld4_a2(pa + 34 + 4 * t), qhb = ld4_a2(pb + 34 + 4 * t);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qa = (qshfl((ib & 1) ? qa1 : qa0, ib >> 1) >> (8 * t)) & 0xFFu;
            const uint32_t qb = (qshfl((ib & 1) ? qb1 : qb0, ib >> 1) >> (8 * t)) & 0xFFu;
            const uint32_t ha = (qshfl(qha, ib >> 1) >> (16 * (ib & 1))) & 0xFFFFu;
            const uint32_t hb = (qshfl(qhb, ib >> 1) >> (16 * (ib & 1))) & 0xFFFFu;
            const uint32_t na = iq1_grid((qa | (((ha >> (3 * t)) & 7u) << 8)));
            const uint32_t nb = iq1_grid((qb | (((hb >> (3 * t)) & 7u) << 8)));
            const uint32_t dta = (ha & 0x8000u) ? 0xB000B000u : 0x30003000u;
            const uint32_t dtb = (hb & 0x8000u) ? 0xB000B000u : 0x30003000u;
            const uint32_t sca = u8_to_h2(2 * ((ha >> 12) & 7u) + 1);
            const uint32_t scb = u8_to_h2(2 * ((hb >> 12) & 7u) + 1);
            uint32_t af0[4], af1[4];
            iq1_n4_h2(na & 0x0F0F0F0Fu, dta, af0[0], af0[2]);
            iq1_n4_h2((na >> 4) & 0x0F0F0F0Fu, dta, af1[0], af1[2]);
            iq1_n4_h2(nb & 0x0F0F0F0Fu, dtb, af0[1], af0[3]);
            iq1_n4_h2((nb >> 4) & 0x0F0F0F0Fu, dtb, af1[1], af1[3]);
            af0[0] = h2_mul(af0[0], sca), af0[2] = h2_mul(af0[2], sca);
            af1[0] = h2_mul(af1[0], sca), af1[2] = h2_mul(af1[2], sca);
            af0[1] = h2_mul(af0[1], scb), af0[3] = h2_mul(af0[3], scb);
            af1[1] = h2_mul(af1[1], scb), af1[3] = h2_mul(af1[3], scb);
            const int xoff = blk * 32 + ib * 4;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (CHECK_X && j && n_mem <= 4 * j) continue;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (!CHECK_X || x_ok[j]) x = __ldg(xp[j] + xoff);
                mma16816(bs[j], af0, x.x, x.y);
                mma16816(bs[j], af1, x.z, x.w);
            }
        }
    } else if constexpr (TY == kIQ1_M) {
        const uint2 qa = __ldg((const uint2*) (pa + 8 * t)), qb = __ldg((const uint2*) (pb + 8 * t));
        const uint32_t qha = __ldg((const uint32_t*) (pa + 32 + 4 * t));
        const uint32_t qhb = __ldg((const uint32_t*) (pb + 32 + 4 * t));
        const uint2 sca_w = __ldg((const uint2*) (pa + 48)), scb_w = __ldg((const uint2*) (pb + 48));
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t q_a = (qshfl((ib & 1) ? qa.y : qa.x, ib >> 1) >> (8 * t)) & 0xFFu;
            const uint32_t q_b = (qshfl((ib & 1) ? qb.y : qb.x, ib >> 1) >> (8 * t)) & 0xFFu;
            const int hsh = 16 * (ib & 1) + 4 * t;
            const uint32_t hna = (qshfl(qha, ib >> 1) >> hsh) & 0xFu;
            const uint32_t hnb = (qshfl(qhb, ib >> 1) >> hsh) & 0xFu;
            const uint32_t na = iq1_grid((q_a | ((hna & 7u) << 8)));
            const uint32_t nb = iq1_grid((q_b | ((hnb & 7u) << 8)));
            const uint32_t dta = (hna & 8u) ? 0xB000B000u : 0x30003000u;
            const uint32_t dtb = (hnb & 8u) ? 0xB000B000u : 0x30003000u;
            const int sh = 16 * ((ib >> 1) & 1) + 6 * (ib & 1) + (t < 2 ? 0 : 3);
            const uint32_t sca = u8_to_h2(2 * ((((ib & 4) ? sca_w.y : sca_w.x) >> sh) & 7u) + 1);
            const uint32_t scb = u8_to_h2(2 * ((((ib & 4) ? scb_w.y : scb_w.x) >> sh) & 7u) + 1);
            uint32_t af0[4], af1[4];
            iq1_n4_h2(na & 0x0F0F0F0Fu, dta, af0[0], af0[2]);
            iq1_n4_h2((na >> 4) & 0x0F0F0F0Fu, dta, af1[0], af1[2]);
            iq1_n4_h2(nb & 0x0F0F0F0Fu, dtb, af0[1], af0[3]);
            iq1_n4_h2((nb >> 4) & 0x0F0F0F0Fu, dtb, af1[1], af1[3]);
            af0[0] = h2_mul(af0[0], sca), af0[2] = h2_mul(af0[2], sca);
            af1[0] = h2_mul(af1[0], sca), af1[2] = h2_mul(af1[2], sca);
            af0[1] = h2_mul(af0[1], scb), af0[3] = h2_mul(af0[3], scb);
            af1[1] = h2_mul(af1[1], scb), af1[3] = h2_mul(af1[3], scb);
            const int xoff = blk * 32 + ib * 4;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (CHECK_X && j && n_mem <= 4 * j) continue;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (!CHECK_X || x_ok[j]) x = __ldg(xp[j] + xoff);
                mma16816(bs[j], af0, x.x, x.y);
                mma16816(bs[j], af1, x.z, x.w);
            }
        }
        da = iq1m_d_u2(sca_w), db = iq1m_d_u2(scb_w);
    } else if constexpr (TY == kIQ2_XXS) {
        da = h2f((uint16_t) ld2_a2(pa)) * 0.125f, db = h2f((uint16_t) ld2_a2(pb)) * 0.125f;
        uint32_t wa = ld2_a2(pa + 2 + 2 * t), wb = ld2_a2(pb + 2 + 2 * t);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nwa = wa, nwb = wb;
            if (ib + 1 < 8) nwa = ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t), nwb = ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t);
            const int sh_b = 8 * (t & 1);
            const uint32_t qa = (qshfl(wa, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t qb = (qshfl(wb, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t auxa = qshfl(wa, 2) | (qshfl(wa, 3) << 16);
            const uint32_t auxb = qshfl(wb, 2) | (qshfl(wb, 3) << 16);
            const uint2 ga = __ldg((const uint2*) (kInkIq2XxsGrid + qa));
            const uint2 gb = __ldg((const uint2*) (kInkIq2XxsGrid + qb));
            const uint32_t sga = iq_signs8((auxa >> (7 * t)) & 127u);
            const uint32_t sgb = iq_signs8((auxb >> (7 * t)) & 127u);
            const uint32_t sca = u8_to_h2(2 * (auxa >> 28) + 1);
            const uint32_t scb = u8_to_h2(2 * (auxb >> 28) + 1);
            uint32_t af0[4], af1[4];
            u8x8_sg_h2(ga.x, ga.y, sga, af0[0], af0[2], af1[0], af1[2]);
            u8x8_sg_h2(gb.x, gb.y, sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = h2_mul(af0[0], sca), af0[2] = h2_mul(af0[2], sca);
            af1[0] = h2_mul(af1[0], sca), af1[2] = h2_mul(af1[2], sca);
            af0[1] = h2_mul(af0[1], scb), af0[3] = h2_mul(af0[3], scb);
            af1[1] = h2_mul(af1[1], scb), af1[3] = h2_mul(af1[3], scb);
            const int xoff = blk * 32 + ib * 4;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (CHECK_X && j && n_mem <= 4 * j) continue;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (!CHECK_X || x_ok[j]) x = __ldg(xp[j] + xoff);
                mma16816(bs[j], af0, x.x, x.y);
                mma16816(bs[j], af1, x.z, x.w);
            }
            wa = nwa, wb = nwb;
        }
    } else if constexpr (TY == kIQ2_XS) {
        da = h2f((uint16_t) ld2_a2(pa)) * 0.125f, db = h2f((uint16_t) ld2_a2(pb)) * 0.125f;
        const uint32_t sca_p = ld2_a2(pa + 66 + 2 * t), scb_p = ld2_a2(pb + 66 + 2 * t);
        uint32_t qa = ld2_a2(pa + 2 + 2 * t), qb = ld2_a2(pb + 2 + 2 * t);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nqa = qa, nqb = qb;
            if (ib + 1 < 8) nqa = ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t), nqb = ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t);
            const uint2 ga = __ldg((const uint2*) (kInkIq2XsGrid + (qa & 511u)));
            const uint2 gb = __ldg((const uint2*) (kInkIq2XsGrid + (qb & 511u)));
            const uint32_t sga = iq_signs8(qa >> 9), sgb = iq_signs8(qb >> 9);
            const int sh = 8 * (ib & 1) + (t < 2 ? 0 : 4);
            const uint32_t sca = u8_to_h2(2 * ((qshfl(sca_p, ib >> 1) >> sh) & 0xFu) + 1);
            const uint32_t scb = u8_to_h2(2 * ((qshfl(scb_p, ib >> 1) >> sh) & 0xFu) + 1);
            uint32_t af0[4], af1[4];
            u8x8_sg_h2(ga.x, ga.y, sga, af0[0], af0[2], af1[0], af1[2]);
            u8x8_sg_h2(gb.x, gb.y, sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = h2_mul(af0[0], sca), af0[2] = h2_mul(af0[2], sca);
            af1[0] = h2_mul(af1[0], sca), af1[2] = h2_mul(af1[2], sca);
            af0[1] = h2_mul(af0[1], scb), af0[3] = h2_mul(af0[3], scb);
            af1[1] = h2_mul(af1[1], scb), af1[3] = h2_mul(af1[3], scb);
            const int xoff = blk * 32 + ib * 4;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (CHECK_X && j && n_mem <= 4 * j) continue;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (!CHECK_X || x_ok[j]) x = __ldg(xp[j] + xoff);
                mma16816(bs[j], af0, x.x, x.y);
                mma16816(bs[j], af1, x.z, x.w);
            }
            qa = nqa, qb = nqb;
        }
    } else if constexpr (TY == kIQ2_S) {
        da = h2f((uint16_t) ld2_a2(pa)) * 0.125f, db = h2f((uint16_t) ld2_a2(pb)) * 0.125f;
        const uint32_t qha_p = ld2_a2(pa + 66 + 2 * t), qhb_p = ld2_a2(pb + 66 + 2 * t);
        const uint32_t sca_p = ld2_a2(pa + 74 + 2 * t), scb_p = ld2_a2(pb + 74 + 2 * t);
        const int off0 = (t < 2 ? 2 : 34) + 2 * (t & 1);
        uint32_t wa = ld2_a2(pa + off0), wb = ld2_a2(pb + off0);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nwa = wa, nwb = wb;
            if (ib + 1 < 8) nwa = ld2_a2(pa + off0 + 4 * (ib + 1)), nwb = ld2_a2(pb + off0 + 4 * (ib + 1));
            const int sh_b = 8 * (t & 1), ib_sh = 8 * (ib & 1);
            const uint32_t qa = (qshfl(wa, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t qb = (qshfl(wb, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t sga = (qshfl(wa, 2 + (t >> 1)) >> sh_b) & 0xFFu;
            const uint32_t sgb = (qshfl(wb, 2 + (t >> 1)) >> sh_b) & 0xFFu;
            const uint32_t qha = (qshfl(qha_p, ib >> 1) >> ib_sh) & 0xFFu;
            const uint32_t qhb = (qshfl(qhb_p, ib >> 1) >> ib_sh) & 0xFFu;
            const int sc_sh = ib_sh + (t < 2 ? 0 : 4);
            const uint32_t sca = u8_to_h2(2 * ((qshfl(sca_p, ib >> 1) >> sc_sh) & 0xFu) + 1);
            const uint32_t scb = u8_to_h2(2 * ((qshfl(scb_p, ib >> 1) >> sc_sh) & 0xFu) + 1);
            const uint2 ga = __ldg((const uint2*) (kInkIq2SGrid + (qa | ((qha << (8 - 2 * t)) & 0x300u))));
            const uint2 gb = __ldg((const uint2*) (kInkIq2SGrid + (qb | ((qhb << (8 - 2 * t)) & 0x300u))));
            uint32_t af0[4], af1[4];
            u8x8_sg_h2(ga.x, ga.y, sga, af0[0], af0[2], af1[0], af1[2]);
            u8x8_sg_h2(gb.x, gb.y, sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = h2_mul(af0[0], sca), af0[2] = h2_mul(af0[2], sca);
            af1[0] = h2_mul(af1[0], sca), af1[2] = h2_mul(af1[2], sca);
            af0[1] = h2_mul(af0[1], scb), af0[3] = h2_mul(af0[3], scb);
            af1[1] = h2_mul(af1[1], scb), af1[3] = h2_mul(af1[3], scb);
            const int xoff = blk * 32 + ib * 4;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (CHECK_X && j && n_mem <= 4 * j) continue;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (!CHECK_X || x_ok[j]) x = __ldg(xp[j] + xoff);
                mma16816(bs[j], af0, x.x, x.y);
                mma16816(bs[j], af1, x.z, x.w);
            }
            wa = nwa, wb = nwb;
        }
    } else if constexpr (TY == kIQ3_XXS) {
        da = h2f((uint16_t) ld2_a2(pa)) * 0.25f, db = h2f((uint16_t) ld2_a2(pb)) * 0.25f;
        const uint8_t* paux0 = ((t < 2) ? pa : pb) + 66 + 2 * (t & 1);
        uint32_t qa = ld2_a2(pa + 2 + 2 * t), qb = ld2_a2(pb + 2 + 2 * t), aux = ld2_a2(paux0);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nqa = qa, nqb = qb, naux = aux;
            if (ib + 1 < 8) {
                nqa = ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t);
                nqb = ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t);
                naux = ld2_a2(paux0 + 4 * (ib + 1));
            }
            const uint32_t ga0 = __ldg(kInkIq3XxsGrid + (qa & 0xFFu));
            const uint32_t ga1 = __ldg(kInkIq3XxsGrid + (qa >> 8));
            const uint32_t gb0 = __ldg(kInkIq3XxsGrid + (qb & 0xFFu));
            const uint32_t gb1 = __ldg(kInkIq3XxsGrid + (qb >> 8));
            const uint32_t auxa = qshfl(aux, 0) | (qshfl(aux, 1) << 16);
            const uint32_t auxb = qshfl(aux, 2) | (qshfl(aux, 3) << 16);
            const uint32_t sga = iq_signs8((auxa >> (7 * t)) & 127u);
            const uint32_t sgb = iq_signs8((auxb >> (7 * t)) & 127u);
            const uint32_t sca = u8_to_h2(2 * (auxa >> 28) + 1);
            const uint32_t scb = u8_to_h2(2 * (auxb >> 28) + 1);
            uint32_t af0[4], af1[4];
            u8x8_sg_h2(ga0, ga1, sga, af0[0], af0[2], af1[0], af1[2]);
            u8x8_sg_h2(gb0, gb1, sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = h2_mul(af0[0], sca), af0[2] = h2_mul(af0[2], sca);
            af1[0] = h2_mul(af1[0], sca), af1[2] = h2_mul(af1[2], sca);
            af0[1] = h2_mul(af0[1], scb), af0[3] = h2_mul(af0[3], scb);
            af1[1] = h2_mul(af1[1], scb), af1[3] = h2_mul(af1[3], scb);
            const int xoff = blk * 32 + ib * 4;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (CHECK_X && j && n_mem <= 4 * j) continue;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (!CHECK_X || x_ok[j]) x = __ldg(xp[j] + xoff);
                mma16816(bs[j], af0, x.x, x.y);
                mma16816(bs[j], af1, x.z, x.w);
            }
            qa = nqa, qb = nqb, aux = naux;
        }
    } else {   // kIQ3_S
        da = h2f((uint16_t) ld2_a2(pa)), db = h2f((uint16_t) ld2_a2(pb));
        const uint32_t qha_p = ld2_a2(pa + 66 + 2 * t), qhb_p = ld2_a2(pb + 66 + 2 * t);
        const uint32_t sc_p = ld2_a2(((t < 2) ? pa : pb) + 106 + 2 * (t & 1));
        const uint8_t* psg0 = ((t < 2) ? pa : pb) + 74 + 2 * (t & 1);
        uint32_t qa = ld2_a2(pa + 2 + 2 * t), qb = ld2_a2(pb + 2 + 2 * t), sg = ld2_a2(psg0);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nqa = qa, nqb = qb, nsg = sg;
            if (ib + 1 < 8) {
                nqa = ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t);
                nqb = ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t);
                nsg = ld2_a2(psg0 + 4 * (ib + 1));
            }
            const int sh_b = 8 * (t & 1), ib_sh = 8 * (ib & 1);
            const uint32_t sga = (qshfl(sg, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t sgb = (qshfl(sg, 2 + (t >> 1)) >> sh_b) & 0xFFu;
            const uint32_t qha = (qshfl(qha_p, ib >> 1) >> ib_sh) & 0xFFu;
            const uint32_t qhb = (qshfl(qhb_p, ib >> 1) >> ib_sh) & 0xFFu;
            const uint32_t ga0 = __ldg(kInkIq3SGrid + ((qa & 0xFFu) | ((qha << (8 - 2 * t)) & 256u)));
            const uint32_t ga1 = __ldg(kInkIq3SGrid + ((qa >> 8) | ((qha << (7 - 2 * t)) & 256u)));
            const uint32_t gb0 = __ldg(kInkIq3SGrid + ((qb & 0xFFu) | ((qhb << (8 - 2 * t)) & 256u)));
            const uint32_t gb1 = __ldg(kInkIq3SGrid + ((qb >> 8) | ((qhb << (7 - 2 * t)) & 256u)));
            const int sc_sh = 4 * (ib & 3);
            const uint32_t sca = u8_to_h2(2 * ((qshfl(sc_p, ib >> 2) >> sc_sh) & 0xFu) + 1);
            const uint32_t scb = u8_to_h2(2 * ((qshfl(sc_p, 2 + (ib >> 2)) >> sc_sh) & 0xFu) + 1);
            uint32_t af0[4], af1[4];
            u8x8_sg_h2(ga0, ga1, sga, af0[0], af0[2], af1[0], af1[2]);
            u8x8_sg_h2(gb0, gb1, sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = h2_mul(af0[0], sca), af0[2] = h2_mul(af0[2], sca);
            af1[0] = h2_mul(af1[0], sca), af1[2] = h2_mul(af1[2], sca);
            af0[1] = h2_mul(af0[1], scb), af0[3] = h2_mul(af0[3], scb);
            af1[1] = h2_mul(af1[1], scb), af1[3] = h2_mul(af1[3], scb);
            const int xoff = blk * 32 + ib * 4;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (CHECK_X && j && n_mem <= 4 * j) continue;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (!CHECK_X || x_ok[j]) x = __ldg(xp[j] + xoff);
                mma16816(bs[j], af0, x.x, x.y);
                mma16816(bs[j], af1, x.z, x.w);
            }
            qa = nqa, qb = nqb, sg = nsg;
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        v[j][0] += da * bs[j][0], v[j][1] += da * bs[j][1];
        v[j][2] += db * bs[j][2], v[j][3] += db * bs[j][3];
    }
}
struct IqDownStep {
    uint32_t da, db, qa, qb;
};
__device__ __forceinline__ IqDownStep iq_down_step_load(const uint8_t* a, const uint8_t* b, int k, int t) {
    const uint8_t* ap = a + (size_t) k * 18;
    const uint8_t* bp = b + (size_t) k * 18;
    return {ld2_a2(ap), ld2_a2(bp), ld4_a2(ap + 2 + 4 * t), ld4_a2(bp + 2 + 4 * t)};
}
// Grouped verify-window IQ / Q2_0 expert kernels (T = 2..8, or T = 9..32 via 8-row tiles): share iq_superblock_mma
// and the exact same SPLIT and reduction order as the T = 1 instantiation, so every member's h and y match
// the one-token path bit-for-bit while reading each expert's weights once for all members in its group/tile.
template <int TY, int SPLIT, int NT, bool Single = false, bool Tiled = false>
__global__ void __launch_bounds__(SPLIT * 32)
experts_block_gu_iq_kernel(const uint8_t* base, const InkExpertDev* experts, InkMoeTables tb,
                           const uint16_t* limbs, uint16_t* h) {
    constexpr int C=kInkHidden, F=kInkInter;
    constexpr size_t off_up = F * (C/256) * iq_gu_block_bytes<TY>();
    static_assert(!Single || NT == 1);
    __shared__ float2 part[SPLIT][NT][Single ? 8 : 32];
    int e, beg, n;
    if constexpr (Tiled) {
        if ((int)blockIdx.y >= *tb.n_tiles) return;
        const int2 tl = tb.tiles[blockIdx.y];
        e = tl.x;
        beg = tl.y;
        const int rem = tb.off[e] + tb.cnt[e] - beg;
        n = rem < 8 ? rem : 8;
    } else {
        if ((int)blockIdx.y >= *tb.nact) return;
        e = tb.active[blockIdx.y];
        beg = tb.off[e];
        n = tb.cnt[e];
    }
    if (n <= 0) return;
    const uint8_t* body=base+experts[e].body_off;
    const auto* hdr=(const InkGgufExpertHeader*)body;
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 8 + gr;
    const int nk = C >> 8;
    constexpr size_t kBytes = iq_gu_block_bytes<TY>();
    const size_t rb = (size_t) nk * kBytes;
    const uint8_t* a = body + sizeof(InkGgufExpertHeader) + (size_t) r * rb;
    const uint8_t* b = a + off_up;
    const uint4* xp[NT];
    bool x_ok[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int mem = (j * 8 + gr) >> 1, limb = gr & 1;
        x_ok[j] = Single || mem < n;
        const int tk = Single ? 0 : (x_ok[j] ? tb.tok_idx[beg + mem] : 0);
        xp[j] = (const uint4*) (limbs + ((size_t) tk * 2 + limb) * C) + t;
    }
    float v[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) v[j][0] = v[j][1] = v[j][2] = v[j][3] = 0.0f;
    for (int blk = split; blk < nk; blk += SPLIT)
        iq_superblock_mma<TY, NT, !Single>(a + (size_t) blk * kBytes, b + (size_t) blk * kBytes, xp, x_ok, blk, n, t, v);
#pragma unroll
    for (int j = 0; j < NT; ++j)
        if (!Single || t == 0) part[split][j][Single ? gr : lane] = make_float2(v[j][0] + v[j][1], v[j][2] + v[j][3]);
    __syncthreads();
    if (split || (Single && t)) return;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float2 tot = part[0][j][Single ? gr : lane];
#pragma unroll
        for (int s = 1; s < SPLIT; ++s) tot.x += part[s][j][Single ? gr : lane].x, tot.y += part[s][j][Single ? gr : lane].y;
        const int mem = j * 4 + t;
        if (mem < n) {
            h[(size_t)(beg+mem)*F+r] = f2h(situ_f32(tot.x*hdr->gate_scale, tot.y*hdr->up_scale));
        }
    }
}

template <int SPLIT, bool Single = false, bool Tiled = false>
__global__ void __launch_bounds__(SPLIT * 32)
experts_block_down_iq4nl_kernel(const uint8_t* base, const InkExpertDev* experts, InkMoeTables tb,
                           const uint16_t* h, const float* weight, float* y) {
    constexpr int C=kInkHidden, F=kInkInter;
    __shared__ float4 part[SPLIT][32];
    int e, beg, n;
    if constexpr (Tiled) {
        if ((int)blockIdx.y >= *tb.n_tiles) return;
        const int2 tl = tb.tiles[blockIdx.y];
        e = tl.x;
        beg = tl.y;
        const int rem = tb.off[e] + tb.cnt[e] - beg;
        n = rem < 8 ? rem : 8;
    } else {
        if ((int)blockIdx.y >= *tb.nact) return;
        e = tb.active[blockIdx.y];
        beg = tb.off[e];
        n = tb.cnt[e];
    }
    if (n <= 0) return;
    const uint8_t* body=base+experts[e].body_off;
    const auto* hdr=(const InkGgufExpertHeader*)body;
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 16 + gr;
    const int nk = F >> 5;
    const size_t rb = (size_t) nk * 18;
    const uint8_t* a = body + experts[e].dn_off + (size_t) r * rb;
    const uint8_t* b = a + 8 * rb;
    const bool x_ok = Single || gr < n;
    const uint2* xp = (const uint2*) (h + (size_t) (Single ? beg : (x_ok ? beg + gr : 0)) * F) + t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (split < nk) {
        IqDownStep cur = iq_down_step_load(a, b, split, t);
        for (int k = split; k < nk; k += SPLIT) {
            IqDownStep nxt = cur;
            if (k + SPLIT < nk) nxt = iq_down_step_load(a, b, k + SPLIT, t);
            const uint32_t la = iq4nl_lut4(cur.qa, false), lb = iq4nl_lut4(cur.qb, false);
            const uint32_t ha = iq4nl_lut4(cur.qa, true), hb = iq4nl_lut4(cur.qb, true);
            const uint32_t af0[4] = {q8_pair(la), q8_pair(lb), q8_pair_hi(la), q8_pair_hi(lb)};
            const uint32_t af1[4] = {q8_pair(ha), q8_pair(hb), q8_pair_hi(ha), q8_pair_hi(hb)};
            uint2 xl = make_uint2(0, 0), xh = xl;
            if (x_ok) xl = __ldg(xp + k * 8), xh = __ldg(xp + k * 8 + 4);
            float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma16816(bs, af0, xl.x, xl.y);
            mma16816(bs, af1, xh.x, xh.y);
            const float da = h2f((uint16_t) cur.da), db = h2f((uint16_t) cur.db);
            v[0] += da * bs[0], v[1] += da * bs[1], v[2] += db * bs[2], v[3] += db * bs[3];
            cur = nxt;
        }
    }
    part[split][lane] = make_float4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    if (split) return;
    float4 tot = part[0][lane];
#pragma unroll
    for (int s = 1; s < SPLIT; ++s) {
        const float4 z = part[s][lane];
        tot.x += z.x, tot.y += z.y, tot.z += z.z, tot.w += z.w;
    }
    if (2 * t < n) {
        const int slot = tb.pairs[beg + 2 * t];
        y[(size_t) slot * C + r] = tot.x * hdr->dn_scale * weight[slot];
        y[(size_t) slot * C + r + 8] = tot.z * hdr->dn_scale * weight[slot];
    }
    if (2 * t + 1 < n) {
        const int slot = tb.pairs[beg + 2 * t + 1];
        y[(size_t) slot * C + r] = tot.y * hdr->dn_scale * weight[slot];
        y[(size_t) slot * C + r + 8] = tot.w * hdr->dn_scale * weight[slot];
    }
}

template <int SPLIT, bool Single = false, bool Tiled = false>
__global__ void __launch_bounds__(SPLIT * 32)
experts_block_down_q2_kernel(const uint8_t* base, const InkExpertDev* experts, InkMoeTables tb,
                           const uint16_t* h, const float* weight, float* y) {
    constexpr int C=kInkHidden, F=kInkInter;
    __shared__ float4 part[SPLIT][32];
    int e, beg, n;
    if constexpr (Tiled) {
        if ((int)blockIdx.y >= *tb.n_tiles) return;
        const int2 tl = tb.tiles[blockIdx.y];
        e = tl.x;
        beg = tl.y;
        const int rem = tb.off[e] + tb.cnt[e] - beg;
        n = rem < 8 ? rem : 8;
    } else {
        if ((int)blockIdx.y >= *tb.nact) return;
        e = tb.active[blockIdx.y];
        beg = tb.off[e];
        n = tb.cnt[e];
    }
    if (n <= 0) return;
    const uint8_t* body=base+experts[e].body_off;
    const auto* hdr=(const InkGgufExpertHeader*)body;
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 16 + gr;
    const int nk = F >> 6;
    const size_t rb = (size_t) nk * 18;
    const uint8_t* a = body + experts[e].dn_off + (size_t) r * rb;
    const uint8_t* b = a + 8 * rb;
    const bool x_ok = Single || gr < n;
    const uint4* xp = (const uint4*) (h + (size_t) (Single ? beg : (x_ok ? beg + gr : 0)) * F) + 2 * t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (split < nk) {
        IqDownStep cur = iq_down_step_load(a, b, split, t);
        for (int k = split; k < nk; k += SPLIT) {
            IqDownStep nxt = cur;
            if (k + SPLIT < nk) nxt = iq_down_step_load(a, b, k + SPLIT, t);
            uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
            if (x_ok) x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
            const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t qa = cur.qa >> (8 * m), qb = cur.qb >> (8 * m);
                const uint32_t af[4] = {q2_pair_h2(qa), q2_pair_h2(qb), q2_pair_h2(qa >> 4), q2_pair_h2(qb >> 4)};
                mma16816(bs, af, xb[2 * m], xb[2 * m + 1]);
            }
            const float da = h2f((uint16_t) cur.da), db = h2f((uint16_t) cur.db);
            v[0] += da * bs[0], v[1] += da * bs[1], v[2] += db * bs[2], v[3] += db * bs[3];
            cur = nxt;
        }
    }
    part[split][lane] = make_float4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    if (split) return;
    float4 tot = part[0][lane];
#pragma unroll
    for (int s = 1; s < SPLIT; ++s) {
        const float4 z = part[s][lane];
        tot.x += z.x, tot.y += z.y, tot.z += z.z, tot.w += z.w;
    }
    if (2 * t < n) {
        const int slot = tb.pairs[beg + 2 * t];
        y[(size_t) slot * C + r] = tot.x * hdr->dn_scale * weight[slot];
        y[(size_t) slot * C + r + 8] = tot.z * hdr->dn_scale * weight[slot];
    }
    if (2 * t + 1 < n) {
        const int slot = tb.pairs[beg + 2 * t + 1];
        y[(size_t) slot * C + r] = tot.y * hdr->dn_scale * weight[slot];
        y[(size_t) slot * C + r + 8] = tot.w * hdr->dn_scale * weight[slot];
    }
}

// Resolve opt-in at model load. Never inspect the environment or query the
// device on the stock dispatch path, including non-IQ layers in a mixed file.
inline bool requested(const char* flag, unsigned gu, unsigned down) {
    if (!flag || flag[0]!='1' || flag[1]!=0 || (down!=20 && down!=42)) return false;
    return gu==16 || gu==17 || gu==18 || gu==19 || gu==21 || gu==22 || gu==29;
}

inline bool launch_fp16(cudaStream_t st, int T, int groups, const uint8_t* base, const InkExpertDev* ex,
                   const InkLayerMoeInfo& info, const float* x, InkMoeWorkspace& ws) {
    if (T<1 || T>64 || !info.verify_iq) return false;
    const unsigned ty=info.gguf_gu_t;
    const bool tiled = (T > 8);
    // The ordinary G32 and float intermediate buffers are idle on this path.
    static_assert(kInkTopK * (kInkInter/32) * sizeof(InkQ8_1_G32) >= 4*kInkHidden);
    auto* limbs=reinterpret_cast<uint16_t*>(ws.hq_g32);
    auto* h=reinterpret_cast<uint16_t*>(ws.h_f32);
    f16_limbs_rows_kernel<<<T*kInkHidden/256,256,0,st>>>(x,T,kInkHidden,limbs);
    dim3 g(kInkInter/8,groups), d(kInkHidden/16,groups);
    // Nine 256-element superblocks. Keep the same reduction for decode and verify.
    switch(ty) {
    case 16:
        if (tiled) experts_block_gu_iq_kernel<16,9,2,false,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T==1 && !ws.batch_invar) experts_block_gu_iq_kernel<16,9,1,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T<=4) experts_block_gu_iq_kernel<16,9,1><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else experts_block_gu_iq_kernel<16,9,2><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        break;
    case 17:
        if (tiled) experts_block_gu_iq_kernel<17,9,2,false,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T==1 && !ws.batch_invar) experts_block_gu_iq_kernel<17,9,1,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T<=4) experts_block_gu_iq_kernel<17,9,1><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else experts_block_gu_iq_kernel<17,9,2><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        break;
    case 18:
        if (tiled) experts_block_gu_iq_kernel<18,9,2,false,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T==1 && !ws.batch_invar) experts_block_gu_iq_kernel<18,9,1,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T<=4) experts_block_gu_iq_kernel<18,9,1><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else experts_block_gu_iq_kernel<18,9,2><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        break;
    case 19:
        if (tiled) experts_block_gu_iq_kernel<19,9,2,false,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T==1 && !ws.batch_invar) experts_block_gu_iq_kernel<19,9,1,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T<=4) experts_block_gu_iq_kernel<19,9,1><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else experts_block_gu_iq_kernel<19,9,2><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        break;
    case 21:
        if (tiled) experts_block_gu_iq_kernel<21,9,2,false,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T==1 && !ws.batch_invar) experts_block_gu_iq_kernel<21,9,1,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T<=4) experts_block_gu_iq_kernel<21,9,1><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else experts_block_gu_iq_kernel<21,9,2><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        break;
    case 22:
        if (tiled) experts_block_gu_iq_kernel<22,9,2,false,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T==1 && !ws.batch_invar) experts_block_gu_iq_kernel<22,9,1,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T<=4) experts_block_gu_iq_kernel<22,9,1><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else experts_block_gu_iq_kernel<22,9,2><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        break;
    case 29:
        if (tiled) experts_block_gu_iq_kernel<29,9,2,false,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T==1 && !ws.batch_invar) experts_block_gu_iq_kernel<29,9,1,true><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else if (T<=4) experts_block_gu_iq_kernel<29,9,1><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        else experts_block_gu_iq_kernel<29,9,2><<<g,288,0,st>>>(base,ex,ws.tb,limbs,h);
        break;
    }
    if (tiled) {
        if (info.gguf_dn_t==20)
            experts_block_down_iq4nl_kernel<8,false,true><<<d,256,0,st>>>(base,ex,ws.tb,h,ws.topk_w,ws.y_pair);
        else
            experts_block_down_q2_kernel<4,false,true><<<d,128,0,st>>>(base,ex,ws.tb,h,ws.topk_w,ws.y_pair);
    } else if (T==1 && !ws.batch_invar) {
        if (info.gguf_dn_t==20)
            experts_block_down_iq4nl_kernel<8,true><<<d,256,0,st>>>(base,ex,ws.tb,h,ws.topk_w,ws.y_pair);
        else
            experts_block_down_q2_kernel<4,true><<<d,128,0,st>>>(base,ex,ws.tb,h,ws.topk_w,ws.y_pair);
    } else if (info.gguf_dn_t==20)
        experts_block_down_iq4nl_kernel<8><<<d,256,0,st>>>(base,ex,ws.tb,h,ws.topk_w,ws.y_pair);
    else
        experts_block_down_q2_kernel<4><<<d,128,0,st>>>(base,ex,ws.tb,h,ws.topk_w,ws.y_pair);
    return true;
}
#include "../../../../downstream/inkling/verify_exact.cuh"
} // namespace verify_iq
