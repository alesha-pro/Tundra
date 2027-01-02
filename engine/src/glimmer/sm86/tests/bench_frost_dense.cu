// SPDX-License-Identifier: MIT
#include "glimmer/kernels/frost_dense.cuh"
#include "glimmer/kernels/gguf.cuh"
#include "glimmer/weights/gguf_tile.hpp"
#include "strata/quant/frost.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cuda_bf16.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace glimmer::frost;
using bf = glimmer::linear::bf;

void ck(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}

// Physical RTX 3090 peak memory bandwidth (384-bit GDDR6X @ 19.5 Gbps).
constexpr double kRtx3090PeakGbs = 936.192;

// Flush L2 cache (6 MiB on RTX 3090) using a 32 MiB streaming buffer before each timed iteration.
__global__ void l2_flush_kernel(uint32_t *buf, size_t n, uint32_t v) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) buf[i] = v;
}

template <class Fn>
double bench_us(Fn fn, uint32_t *flush_buf, size_t flush_words, int warmup,
                int iters, cudaStream_t st) {
  for (int i = 0; i < warmup; ++i) fn();
  ck(cudaStreamSynchronize(st));
  std::vector<float> ms_list;
  ms_list.reserve(iters);
  cudaEvent_t a{}, b{};
  ck(cudaEventCreate(&a));
  ck(cudaEventCreate(&b));
  for (int i = 0; i < iters; ++i) {
    l2_flush_kernel<<<static_cast<unsigned>((flush_words + 255) / 256), 256, 0, st>>>(
        flush_buf, flush_words, static_cast<uint32_t>(i));
    ck(cudaEventRecord(a, st));
    fn();
    ck(cudaEventRecord(b, st));
    ck(cudaEventSynchronize(b));
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, a, b));
    ms_list.push_back(ms);
  }
  ck(cudaEventDestroy(a));
  ck(cudaEventDestroy(b));
  std::sort(ms_list.begin(), ms_list.end());
  return static_cast<double>(ms_list[ms_list.size() / 2]) * 1000.0;
}

// Fill synthetic FROST tiles matching the exact qtype tile geometry and verify 0 NaN/Inf FP16 scales.
size_t fill_and_verify_synthetic_frost_tiles(void *dev_ptr, size_t bytes, int tile_bytes,
                                             uint32_t seed, const char *label) {
  if (bytes == 0 || (bytes % size_t(tile_bytes)) != 0) {
    throw std::runtime_error(std::string(label) + ": byte size not divisible by tile_bytes");
  }
  std::mt19937 rng(seed);
  std::vector<uint8_t> host(bytes);
  for (size_t i = 0; i < bytes; ++i) host[i] = static_cast<uint8_t>(rng() & 0xFFu);
  const size_t n_tiles = bytes / size_t(tile_bytes);
  for (size_t t = 0; t < n_tiles; ++t) {
    uint8_t *tile = host.data() + t * size_t(tile_bytes);
    auto *scales = reinterpret_cast<uint16_t *>(tile + tile_bytes - 32);
    for (int r = 0; r < 16; ++r) {
      // Exponent in [10..18] (finite normal FP16 magnitudes), random sign bit (bank selector).
      const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
      const uint16_t exp = static_cast<uint16_t>((10u + (rng() % 9u)) << 10);
      const uint16_t mant = static_cast<uint16_t>(rng() & 0x3FFu);
      scales[r] = static_cast<uint16_t>(sign | exp | mant);
    }
  }
  size_t non_finite_scales = 0;
  for (size_t t = 0; t < n_tiles; ++t) {
    const uint8_t *tile = host.data() + t * size_t(tile_bytes);
    const auto *scales = reinterpret_cast<const uint16_t *>(tile + tile_bytes - 32);
    for (int r = 0; r < 16; ++r) {
      if (((scales[r] >> 10) & 0x1Fu) == 0x1Fu) {
        ++non_finite_scales;
      }
    }
  }
  if (non_finite_scales != 0) {
    throw std::runtime_error(std::string(label) + ": found non-finite FP16 scales=" +
                             std::to_string(non_finite_scales));
  }
  ck(cudaMemcpy(dev_ptr, host.data(), bytes, cudaMemcpyHostToDevice));
  return n_tiles * 16u;
}

void verify_finite_bf16(const bf *dev_ptr, size_t count, cudaStream_t st, const char *label) {
  ck(cudaStreamSynchronize(st));
  std::vector<bf> host(count);
  ck(cudaMemcpy(host.data(), dev_ptr, count * sizeof(bf), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(__bfloat162float(host[i]))) {
      throw std::runtime_error(std::string(label) + ": non-finite BF16 output at index " +
                               std::to_string(i));
    }
  }
}

void fill_random_bf16(bf *dev_ptr, size_t count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<bf> host(count);
  for (auto &v : host) v = __float2bfloat16_rn(nd(rng));
  ck(cudaMemcpy(dev_ptr, host.data(), count * sizeof(bf), cudaMemcpyHostToDevice));
}

} // namespace

int main() {
  int dev = 0;
  ck(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, dev));
  std::printf("Device: %s (SM %d.%d, %d SMs, L2=%d KiB)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              prop.l2CacheSize / 1024);

  cudaStream_t st{};
  ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  const size_t flush_words = (32ULL << 20) / sizeof(uint32_t);
  uint32_t *flush_buf = nullptr;
  ck(cudaMalloc(&flush_buf, flush_words * sizeof(uint32_t)));

  constexpr int D = 6656;
  constexpr int FF = 19968;
  constexpr int MaxM = 256;

  // Allocate separate properly initialized FROST3 (960 B tile) and FROST4 (1184 B tile) buffers
  // so every type reads finite normal FP16 scales at its exact tile offset (0 NaN/Inf scales).
  const size_t w_gu_f3 = tundra::frost::dense_bytes(160, FF, D);
  const size_t w_gu_f4 = tundra::frost::dense_bytes(161, FF, D);
  const size_t w_dn_f3 = tundra::frost::dense_bytes(160, D, FF);
  const size_t w_dn_f4 = tundra::frost::dense_bytes(161, D, FF);

  uint8_t *d_wg_f3 = nullptr, *d_wu_f3 = nullptr, *d_wd_f3 = nullptr;
  uint8_t *d_wg_f4 = nullptr, *d_wu_f4 = nullptr, *d_wd_f4 = nullptr;
  ck(cudaMalloc(&d_wg_f3, w_gu_f3));
  ck(cudaMalloc(&d_wu_f3, w_gu_f3));
  ck(cudaMalloc(&d_wd_f3, w_dn_f3));
  ck(cudaMalloc(&d_wg_f4, w_gu_f4));
  ck(cudaMalloc(&d_wu_f4, w_gu_f4));
  ck(cudaMalloc(&d_wd_f4, w_dn_f4));
  const size_t f3_scales =
      fill_and_verify_synthetic_frost_tiles(d_wg_f3, w_gu_f3, tundra::frost::tile_bytes(160), 101, "FROST3 gate") +
      fill_and_verify_synthetic_frost_tiles(d_wu_f3, w_gu_f3, tundra::frost::tile_bytes(160), 102, "FROST3 up") +
      fill_and_verify_synthetic_frost_tiles(d_wd_f3, w_dn_f3, tundra::frost::tile_bytes(160), 103, "FROST3 down");
  const size_t f4_scales =
      fill_and_verify_synthetic_frost_tiles(d_wg_f4, w_gu_f4, tundra::frost::tile_bytes(161), 11, "FROST4 gate") +
      fill_and_verify_synthetic_frost_tiles(d_wu_f4, w_gu_f4, tundra::frost::tile_bytes(161), 12, "FROST4 up") +
      fill_and_verify_synthetic_frost_tiles(d_wd_f4, w_dn_f4, tundra::frost::tile_bytes(161), 13, "FROST4 down");
  std::printf("Scale pre-check: FROST3(160) %zu scales checked (0 NaN/Inf), FROST4(161) %zu scales checked (0 NaN/Inf)\n",
              f3_scales, f4_scales);

  bf *d_x = nullptr, *d_y_gu0 = nullptr, *d_y_gu1 = nullptr, *d_y_dn = nullptr;
  ck(cudaMalloc(&d_x, size_t(MaxM) * FF * sizeof(bf)));
  ck(cudaMalloc(&d_y_gu0, size_t(MaxM) * FF * sizeof(bf)));
  ck(cudaMalloc(&d_y_gu1, size_t(MaxM) * FF * sizeof(bf)));
  ck(cudaMalloc(&d_y_dn, size_t(MaxM) * D * sizeof(bf)));
  fill_random_bf16(d_x, size_t(MaxM) * FF, 21);

  const size_t ws_bytes = 64ULL << 20;
  void *scratch = nullptr;
  ck(cudaMalloc(&scratch, ws_bytes));

  DenseCompute dc(tundra::frost::defaults_zero);
  dc.prepare();

  std::puts("\n--- SYNTHETIC Dense FROST Microbenchmark (random tiles, cold L2, RTX 3090 peak = 936.2 GB/s) ---");
  std::puts("NOTE: Standalone kernel microbench on synthetic tiles; NOT real Rank::project runner A/B timing.");
  std::printf("%-32s %4s %9s %9s %7s %8s\n", "Kernel / Shape (Act)", "M", "Med(us)", "Eff GB/s", "%Peak", "TFLOP/s");

  auto report = [](const char *name, int m, double us, double bytes, double flops) {
    const double gbs = (bytes / 1e9) / (us / 1e6);
    const double pct = 100.0 * gbs / kRtx3090PeakGbs;
    const double tflops = (flops / 1e12) / (us / 1e6);
    std::printf("%-32s %4d %9.1f %9.1f %6.1f%% %8.2f\n", name, m, us, gbs, pct, tflops);
  };

  for (int m : {1, 8, 16, 128, 256}) {
    const int iters = (m <= 16) ? 31 : 15;
    // 1) FROST3 (160) gate_up fused dual [2 x 19968 x 6656] (A32)
    {
      glimmer::linear::Job j{};
      j.m = m; j.x = d_x; j.count = 2; j.frost_a64 = false;
      j.w[0] = {{FF, D, 0, 160}, d_wg_f3, nullptr, nullptr};
      j.w[1] = {{FF, D, 0, 160}, d_wu_f3, nullptr, nullptr};
      j.direct[0] = d_y_gu0; j.direct[1] = d_y_gu1;
      const double us = bench_us([&] { dc.run(j, scratch, ws_bytes, st); },
                                 flush_buf, flush_words, 5, iters, st);
      verify_finite_bf16(d_y_gu0, size_t(m) * FF, st, "FROST3 gate out");
      verify_finite_bf16(d_y_gu1, size_t(m) * FF, st, "FROST3 up out");
      report("FROST3 gate+up 19968x6656 (A32)", m, us, 2.0 * double(w_gu_f3),
             2.0 * 2.0 * double(m) * double(FF) * double(D));
    }
    // 2) FROST4 (161) gate_up fused dual [2 x 19968 x 6656] (A32)
    {
      glimmer::linear::Job j{};
      j.m = m; j.x = d_x; j.count = 2; j.frost_a64 = false;
      j.w[0] = {{FF, D, 0, 161}, d_wg_f4, nullptr, nullptr};
      j.w[1] = {{FF, D, 0, 161}, d_wu_f4, nullptr, nullptr};
      j.direct[0] = d_y_gu0; j.direct[1] = d_y_gu1;
      const double us = bench_us([&] { dc.run(j, scratch, ws_bytes, st); },
                                 flush_buf, flush_words, 5, iters, st);
      verify_finite_bf16(d_y_gu0, size_t(m) * FF, st, "FROST4 gate out");
      verify_finite_bf16(d_y_gu1, size_t(m) * FF, st, "FROST4 up out");
      report("FROST4 gate+up 19968x6656 (A32)", m, us, 2.0 * double(w_gu_f4),
             2.0 * 2.0 * double(m) * double(FF) * double(D));
    }
    // 3) FROST3 (160) down [6656 x 19968] (A64, matching runner down projection)
    {
      glimmer::linear::Job j{};
      j.m = m; j.x = d_x; j.count = 1; j.frost_a64 = true;
      j.w[0] = {{D, FF, 0, 160}, d_wd_f3, nullptr, nullptr};
      j.rounded = d_y_dn;
      const double us = bench_us([&] { dc.run(j, scratch, ws_bytes, st); },
                                 flush_buf, flush_words, 5, iters, st);
      verify_finite_bf16(d_y_dn, size_t(m) * D, st, "FROST3 down out");
      report("FROST3 down 6656x19968 (A64)", m, us, double(w_dn_f3),
             2.0 * double(m) * double(D) * double(FF));
    }
    // 4) FROST4 (161) down [6656 x 19968] (A64, matching runner down projection)
    {
      glimmer::linear::Job j{};
      j.m = m; j.x = d_x; j.count = 1; j.frost_a64 = true;
      j.w[0] = {{D, FF, 0, 161}, d_wd_f4, nullptr, nullptr};
      j.rounded = d_y_dn;
      const double us = bench_us([&] { dc.run(j, scratch, ws_bytes, st); },
                                 flush_buf, flush_words, 5, iters, st);
      verify_finite_bf16(d_y_dn, size_t(m) * D, st, "FROST4 down out");
      report("FROST4 down 6656x19968 (A64)", m, us, double(w_dn_f4),
             2.0 * double(m) * double(D) * double(FF));
    }
    // 5) Full FFN FROST3.5 (gate+up 160 A32 + SwiGLU + down 161 A64)
    {
      glimmer::linear::Weight wg{{FF, D, 0, 160}, d_wg_f3, nullptr, nullptr};
      glimmer::linear::Weight wu{{FF, D, 0, 160}, d_wu_f3, nullptr, nullptr};
      glimmer::linear::Weight wd{{D, FF, 0, 161}, d_wd_f4, nullptr, nullptr};
      const double us = bench_us(
          [&] { dc.run_dense_ffn(wg, wu, wd, d_x, m, true, d_y_dn, nullptr, scratch, ws_bytes, st); },
          flush_buf, flush_words, 5, iters, st);
      verify_finite_bf16(d_y_dn, size_t(m) * D, st, "FROST3.5 FFN TP1 out");
      report("FROST3.5 full FFN TP1 (A32+A64)", m, us, 2.0 * double(w_gu_f3) + double(w_dn_f4),
             3.0 * 2.0 * double(m) * double(D) * double(FF));
    }
    // 6) TP2 shard FROST3.5 (FF/2 = 9984)
    {
      glimmer::linear::Weight wg{{FF / 2, D, 0, 160}, d_wg_f3, nullptr, nullptr};
      glimmer::linear::Weight wu{{FF / 2, D, 0, 160}, d_wu_f3, nullptr, nullptr};
      glimmer::linear::Weight wd{{D, FF / 2, 0, 161}, d_wd_f4, nullptr, nullptr};
      const double us = bench_us(
          [&] { dc.run_dense_ffn(wg, wu, wd, d_x, m, true, d_y_dn, nullptr, scratch, ws_bytes, st); },
          flush_buf, flush_words, 5, iters, st);
      verify_finite_bf16(d_y_dn, size_t(m) * D, st, "FROST3.5 FFN TP2 out");
      const double bytes_tp2 =
          2.0 * double(tundra::frost::dense_bytes(160, FF / 2, D)) +
          double(tundra::frost::dense_bytes(161, D, FF / 2));
      report("FROST3.5 full FFN TP2 (A32+A64)", m, us, bytes_tp2,
             3.0 * 2.0 * double(m) * double(D) * double(FF / 2));
    }
  }
  std::puts("Output finiteness check: ALL FROST3/FROST4/FROST3.5 benchmark outputs finite (0 NaN/Inf).");

  // Baseline comparison: SYNTHETIC zeroed Glimmer GGUF Q4_K (12) and IQ3_XXS (18) on the same shapes.
  std::puts("\n--- SYNTHETIC Baseline glimmer::gguf::Compute (ZEROED tiles, Q4_K=12, IQ3_XXS=18; no SwiGLU) ---");
  std::printf("%-32s %4s %9s %9s %7s %8s\n", "Kernel / Shape (Zeroed)", "M", "Med(us)", "Eff GB/s", "%Peak", "TFLOP/s");
  glimmer::gguf::Compute gguf_exec(st);
  float *d_norm = nullptr;
  ck(cudaMalloc(&d_norm, size_t(FF) * sizeof(float)));
  ck(cudaMemset(d_norm, 0, size_t(FF) * sizeof(float)));

  for (int qtype : {12, 18}) {
    const char *qname = (qtype == 12) ? "Q4_K" : "IQ3_XXS";
    const int tb = glimmer::gguf::tile_bytes(qtype);
    const size_t b_gu = size_t(FF / 8) * size_t(D / 256) * size_t(tb);
    const size_t b_dn = size_t(D / 8) * size_t(FF / 256) * size_t(tb);
    uint8_t *bw_g = nullptr, *bw_u = nullptr, *bw_d = nullptr;
    ck(cudaMalloc(&bw_g, b_gu));
    ck(cudaMalloc(&bw_u, b_gu));
    ck(cudaMalloc(&bw_d, b_dn));
    ck(cudaMemset(bw_g, 0, b_gu));
    ck(cudaMemset(bw_u, 0, b_gu));
    ck(cudaMemset(bw_d, 0, b_dn));

    for (int m : {1, 16, 128}) {
      const int iters = (m <= 16) ? 31 : 15;
      {
        glimmer::linear::Job j{};
        j.m = m; j.x = d_x; j.count = 2;
        j.w[0] = {{FF, D, 0, qtype}, bw_g, nullptr, d_norm};
        j.w[1] = {{FF, D, 0, qtype}, bw_u, nullptr, d_norm};
        j.direct[0] = d_y_gu0; j.direct[1] = d_y_gu1;
        const double us = bench_us(
            [&] { gguf_exec.forget(); gguf_exec.run(j, scratch, ws_bytes, nullptr, st); },
            flush_buf, flush_words, 5, iters, st);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s gate+up 19968x6656", qname);
        report(lbl, m, us, 2.0 * double(b_gu), 2.0 * 2.0 * double(m) * double(FF) * double(D));
      }
      {
        glimmer::linear::Job j{};
        j.m = m; j.x = d_x; j.count = 1;
        j.w[0] = {{D, FF, 0, qtype}, bw_d, nullptr, d_norm};
        j.rounded = d_y_dn;
        const double us = bench_us(
            [&] { gguf_exec.forget(); gguf_exec.run(j, scratch, ws_bytes, nullptr, st); },
            flush_buf, flush_words, 5, iters, st);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s down 6656x19968", qname);
        report(lbl, m, us, double(b_dn), 2.0 * double(m) * double(D) * double(FF));
      }
    }
    ck(cudaFree(bw_g));
    ck(cudaFree(bw_u));
    ck(cudaFree(bw_d));
  }

  ck(cudaFree(d_norm));
  ck(cudaFree(scratch));
  ck(cudaFree(d_x));
  ck(cudaFree(d_y_gu0));
  ck(cudaFree(d_y_gu1));
  ck(cudaFree(d_y_dn));
  ck(cudaFree(d_wg_f3));
  ck(cudaFree(d_wu_f3));
  ck(cudaFree(d_wd_f3));
  ck(cudaFree(d_wg_f4));
  ck(cudaFree(d_wu_f4));
  ck(cudaFree(d_wd_f4));
  ck(cudaFree(flush_buf));
  ck(cudaStreamDestroy(st));
  return 0;
}
