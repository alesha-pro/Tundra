// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::rope_q64 {

// Process constant, set before graph capture. Start with a fresh KV cache
// when changing this switch. Only the two unscaled geometries below opt in.
inline bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_ROPE_Q64");
        return e && e[0] == '1' && e[1] == 0;
    }();
    return on;
}

// round(2^64 * base^(-i/pairs) / (2*pi)), tools/gen_rope_q64.py.
// The device pass needs addressable storage for a run-time pair index.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define STRATA_Q64_TABLE static __device__ __constant__
#else
#define STRATA_Q64_TABLE inline constexpr
#endif
STRATA_Q64_TABLE uint64_t qwen4[32] = {
    0x28be60db9391054aULL, 0x189f0a3c85e17ff7ULL, 0x0ee0e780ee2a8099ULL, 0x08fdb50634ad64e9ULL,
    0x056ee9ce86c0d77bULL, 0x0348861db6ff0ba2ULL, 0x01fbecf10dbdd0deULL, 0x0132f00521ab21dbULL,
    0x00b97b348cbc83bdULL, 0x007015edf6892b10ULL, 0x0043bba356e4aa55ULL, 0x0028ee47da8a4b27ULL,
    0x0018bbfcb87996fdULL, 0x000ef265a1ea1cbfULL, 0x00090847242ea910ULL, 0x0005754d1a81587fULL,
    0x00034c6251ecf9e5ULL, 0x0001fe421c14f77cULL, 0x00013458e2f59024ULL, 0x0000ba55468e04e5ULL,
    0x00007099b56a9540ULL, 0x0000440b458d556aULL, 0x0000291e672b1bc5ULL, 0x000018d9113ceeedULL,
    0x00000f03f853d5b6ULL, 0x00000912e5afbd9cULL, 0x0000057bb7e91a43ULL, 0x00000350430ff7cbULL,
    0x000002009a05335dULL, 0x00000135c3690ec6ULL, 0x000000bb3058f1f0ULL, 0x000000711e17cd67ULL,
};
STRATA_Q64_TABLE uint64_t glimmer[64] = {
    0x28be60db9391054aULL, 0x2130c415f3514ea0ULL, 0x1b099caaeb289198ULL, 0x160676e367bd4de6ULL,
    0x11f130b61c287931ULL, 0x0e9db1244192bf71ULL, 0x0be80bf811771acdULL, 0x09b2fdcd660f744dULL,
    0x07e6b006746579b8ULL, 0x066fb75756cc8723ULL, 0x053e420be239f5f2ULL, 0x04456d2eb6e7c094ULL,
    0x037ab95c63e892bbULL, 0x02d5996384cc1f49ULL, 0x024f15e9666a7dd8ULL, 0x01e1822dbdce9a53ULL,
    0x01883ec0e5870a91ULL, 0x013f8796b76e6bcdULL, 0x01044b5ace1553b2ULL, 0x00d40a4eee9e63f7ULL,
    0x00acbb4dc9a23f60ULL, 0x008cb5ce9703fd40ULL, 0x00729ffc19e62199ULL, 0x005d601d9ec3f253ULL,
    0x004c10b4617af38aULL, 0x003df6ccff12560bULL, 0x00327a1c62c4ef45ULL, 0x00291e93003c9fd0ULL,
    0x00217f20f7661d20ULL, 0x001b49729b54b055ULL, 0x00163a775043dd8fULL, 0x00121b8d3e0d1479ULL,
    0x000ec0334892a2e2ULL, 0x000c042869c904d7ULL, 0x0009c9e4265a1659ULL, 0x0007f9579830ea34ULL,
    0x00067ee99a2a4482ULL, 0x00054aa31ebf5cf6ULL, 0x00044f82c3b784ceULL, 0x000382f05cb3ebd0ULL,
    0x0002dc4a879fd26fULL, 0x00025489774752c3ULL, 0x0001e5f3056cb8ddULL, 0x00018bdcd85245a8ULL,
    0x00014279ffb3a5e5ULL, 0x000106b1e9013616ULL, 0x0000d5feef90d3d5ULL, 0x0000ae531fa60343ULL,
    0x00008e0206251efcULL, 0x000073ae9d4e24cfULL, 0x00005e3c934872faULL, 0x00004cc44b793b37ULL,
    0x00003e8919196a4cULL, 0x000032f14983a85eULL, 0x0000297fa84344b1ULL, 0x000021ce36dc9ff6ULL,
    0x00001b89df4317aeULL, 0x0000166ef283c94fULL, 0x000012464dc9f35dULL, 0x00000ee306e650b5ULL,
    0x00000c20873a521dULL, 0x000009e100905197ULL, 0x0000080c2b350e40ULL, 0x0000068e3fbde7a8ULL,
};
#undef STRATA_Q64_TABLE

// The low word is the phase in turns. Round to the nearest quadrant, then
// express the signed remainder in half turns for sincospi, in [-1/4, 1/4].
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline void rotate(uint64_t step, int64_t pos, float& c, float& s) {
    constexpr uint64_t eighth = uint64_t(1) << 61;
    const uint64_t phase = step * uint64_t(pos);
    const uint64_t biased = phase + eighth;
    const unsigned quadrant = unsigned(biased >> 62);
    const int64_t residual = int64_t(biased & (2 * eighth - 1)) - int64_t(eighth);
    const float x = float(residual) * 0x1p-63f;
    float sn, cs;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    sincospif(x, &sn, &cs);
#elif defined(__APPLE__)
    __sincospif(x, &sn, &cs);
#else
    const double a = 0x1.921fb54442d18p+1 * x;
    sn = float(std::sin(a));
    cs = float(std::cos(a));
#endif
    c = quadrant & 1 ? -sn : cs;
    s = quadrant & 1 ? cs : sn;
    if (quadrant & 2) {
        c = -c;
        s = -s;
    }
}

}  // namespace strata::kernels::rope_q64
