// SPDX-License-Identifier: MIT
// Regression test for IQ2_XXS FP32-then-FP16 rounding in DS4_TC_TILES=1 (set_tc2_kernel)
// using the 0x1415 / nibble 1 / sign 0 / grid 43 counterexample (0x241d vs 0x241e).
#include "ds4_iq.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::ds4::gguf::iq;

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
    explicit Buf(size_t n) {
        cuda_check(cudaMallocManaged(&p, n * sizeof(T)));
        std::memset(p, 0, n * sizeof(T));
    }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "ds4_iq2_exact_test: no CUDA device, skipping\n");
        return 77;
    }

    // iq2xxs_grid[1] == 0x080808080808082b: lane 0 holds grid value 0x2b (43).
    constexpr int grid_idx = 1;
    constexpr int grid_lane = 0;

    // Minimal valid set_down dimensions: 1 expert, 32 rows (> 16 so tensor-core tiles run),
    // n_ff = 256 (1 IQ2_XXS block), n_embd = 64.
    constexpr int kRows = 32;
    constexpr int kFf = 256;
    constexpr int kEmbd = 64;
    const size_t rb = row_bytes(kIQ2_XXS, kFf);   // 66 bytes per row
    const size_t wbytes = (size_t) kEmbd * rb;

    Buf<uint8_t> w(wbytes);
    Buf<int> bounds(2);
    Buf<uint16_t> xh((size_t) kRows * kFf);
    Buf<float> y((size_t) kRows * kEmbd);

    bounds.p[0] = 0;
    bounds.p[1] = kRows;

    // Row 0, sub-block 0, quad 0: FP16 scale 0x1415, upper nibble 1 (multiplier 3/8), sign bits 0, grid byte 43.
    uint8_t* blk = w.p;
    blk[0] = 0x15u;
    blk[1] = 0x14u;
    blk[2 + 0] = (uint8_t) grid_idx;
    const uint32_t aux = 1u << 28;   // upper nibble = 1 -> (2*1 + 1) * 0.125 = 3/8; all 28 sign bits = 0
    std::memcpy(blk + 2 + 4, &aux, 4);

    // One-hot FP16 input = 1.0 (0x3c00) at column = grid_lane so dot product equals the exact FP16-rounded weight.
    for (int r = 0; r < kRows; ++r) {
        xh.p[(size_t) r * kFf + (size_t) grid_lane] = 0x3c00u;
    }

    SetArgs a{};
    a.wbase = w.p;
    a.stride = wbytes;
    a.tr[2] = 0;
    a.bounds = bounds.p;
    a.row0 = 0;
    a.max_rows = kRows;
    a.n_exp = 1;
    a.n_embd = kEmbd;
    a.n_ff = kFf;
    a.xh = xh.p;
    a.ldx = kFf;
    a.y = y.p;
    a.ldo = kEmbd;
    a.td = kIQ2_XXS;
    a.skip_le = 0;

    check(set_down(a, 0), "set_down(kIQ2_XXS) returned false");
    cuda_check(cudaDeviceSynchronize());

    // Exact FP32-then-half value: half((0.00099658966064453125 * 3 / 8) * 43) = 0.0160675048828125 (0x241d).
    // Approximate half(half(x) * 43) would yield 0.016082763671875 (0x241e).
    constexpr float kExpected = 0.0160675048828125f;
    const char* env = std::getenv("DS4_TC_TILES");
    const int tiles_on = env != nullptr && std::atoi(env) != 0 ? 1 : 0;
    for (int r = 0; r < kRows; ++r) {
        const float got = y.p[(size_t) r * kEmbd];
        if (got != kExpected) {
            std::fprintf(stderr, "FAIL row %d: got=%.10f expected=%.10f (DS4_TC_TILES=%d)\n",
                         r, got, kExpected, tiles_on);
            return 1;
        }
    }
    std::fprintf(stderr, "ds4_iq2_exact_test: ALL PASS (DS4_TC_TILES=%d, got=%.10f == 0x241d)\n",
                 tiles_on, y.p[0]);
    return 0;
}
