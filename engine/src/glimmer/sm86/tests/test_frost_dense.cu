// SPDX-License-Identifier: MIT
#include "glimmer/kernels/frost_dense.cuh"
#include "strata/quant/frost_dense_ref.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace glimmer::frost;
using namespace tundra::frost;
using namespace tundra::frost::ref;
using bf = glimmer::linear::bf;

void cu_check(cudaError_t s, const char *what) {
  if (s != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
  }
}

void require(bool ok, const std::string &msg) {
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

template <class T>
struct DevBuf {
  T *ptr = nullptr;
  size_t count = 0;
  explicit DevBuf(size_t n) : count(n) {
    if (n > 0) cu_check(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
  }
  DevBuf(const std::vector<T> &host) : DevBuf(host.size()) {
    if (!host.empty()) {
      cu_check(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy H2D");
    }
  }
  ~DevBuf() {
    if (ptr) (void)cudaFree(ptr);
  }
  DevBuf(const DevBuf &) = delete;
  DevBuf &operator=(const DevBuf &) = delete;
};

// Build a synthetic dense [N, K] FROST matrix with exact power-of-two scales
// (alternating banks, varying per row and per K128 tile) and controlled codes
// covering all boundary indices (7/8, 31/32, 63/64, 127) and negative codes.
std::vector<uint8_t> make_dense_weights(int type, int N, int K, uint32_t seed) {
  std::mt19937 rng(seed);
  const size_t tb = static_cast<size_t>(tile_bytes(type));
  const int n_rg = N / 16;
  const int n_kt = K / 128;
  std::vector<uint8_t> out(static_cast<size_t>(n_rg) * static_cast<size_t>(n_kt) * tb);
  const int max_code = (type == FROST3) ? 8 : 16;
  const int max_tid = (type == FROST3) ? 32 : 16;

  std::array<uint8_t, 16 * 128> codes{};
  std::array<uint8_t, 16 * 16> tids{};
  std::array<uint16_t, 16> scales{};
  for (int rg = 0; rg < n_rg; ++rg) {
    for (int kt = 0; kt < n_kt; ++kt) {
      for (int r = 0; r < 16; ++r) {
        // Power-of-two scales {0.25, 0.5, 1.0, 2.0} keep integer-derived FP32 sums exact.
        const float mag = 0.25f * static_cast<float>(1 << ((rg + kt + r) % 4));
        const bool bank1 = ((rg + kt + r) % 2) != 0;
        scales[r] = fp32_to_fp16(bank1 ? -mag : mag);
        for (int g = 0; g < 16; ++g) {
          tids[r * 16 + g] = static_cast<uint8_t>(rng() % max_tid);
        }
        for (int c = 0; c < 128; ++c) {
          codes[r * 128 + c] = static_cast<uint8_t>(rng() % max_code);
        }
        // Explicitly exercise boundary indices and extreme codes on every tile.
        codes[r * 128 + 0] = 0;
        codes[r * 128 + 7] = static_cast<uint8_t>(max_code - 1);
        codes[r * 128 + 8] = (type == FROST4) ? 8 : 0;
        codes[r * 128 + 31] = static_cast<uint8_t>(max_code - 1);
        codes[r * 128 + 32] = (type == FROST4) ? 15 : 7;
        codes[r * 128 + 63] = 0;
        codes[r * 128 + 64] = (type == FROST4) ? 12 : 4;
        codes[r * 128 + 127] = static_cast<uint8_t>(max_code - 1);
      }
      uint8_t *dst =
          out.data() + (static_cast<size_t>(rg) * static_cast<size_t>(n_kt) + static_cast<size_t>(kt)) * tb;
      pack_tile(type, codes.data(), tids.data(), scales.data(), dst);
    }
  }
  return out;
}

// Build Q8Pair activations with small integer codes and unequal power-of-two
// scales across adjacent K32/K64/K128 blocks so FP32 accumulation is exact.
void make_exact_q8_acts(int M, int K, ActMode mode, uint32_t seed,
                        std::vector<Q8Pair> &pairs,
                        std::vector<int8_t> &raw_q,
                        std::vector<float> &d_k32,
                        std::vector<float> &d_k64) {
  std::mt19937 rng(seed);
  const int k_steps = K / 64;
  pairs.assign(static_cast<size_t>(M) * static_cast<size_t>(k_steps), Q8Pair{});
  raw_q.assign(static_cast<size_t>(M) * static_cast<size_t>(K), 0);
  d_k32.assign(static_cast<size_t>(M) * static_cast<size_t>(K / 32), 0.f);
  d_k64.assign(static_cast<size_t>(M) * static_cast<size_t>(k_steps), 0.f);

  for (int m = 0; m < M; ++m) {
    for (int h = 0; h < k_steps; ++h) {
      Q8Pair &blk = pairs[static_cast<size_t>(m) * static_cast<size_t>(k_steps) + static_cast<size_t>(h)];
      // Keep activations small ([-7, 7]) and scales in {0.25, 0.5, 1.0, 2.0}
      // so full K=19968 dot products stay well inside 2^24 exact FP32 integer range.
      const float s0 = 0.25f * static_cast<float>(1 << ((m + 2 * h) % 4));
      const float s1 = (mode == ActMode::A64)
                           ? s0
                           : (0.25f * static_cast<float>(1 << ((m + 2 * h + 1) % 4)));
      blk.d0 = s0;
      blk.d1 = s1;
      d_k32[static_cast<size_t>(m) * static_cast<size_t>(K / 32) + static_cast<size_t>(2 * h)] = s0;
      d_k32[static_cast<size_t>(m) * static_cast<size_t>(K / 32) + static_cast<size_t>(2 * h + 1)] = s1;
      d_k64[static_cast<size_t>(m) * static_cast<size_t>(k_steps) + static_cast<size_t>(h)] = s0;
      auto *dst_q = reinterpret_cast<int8_t *>(blk.q);
      for (int i = 0; i < 64; ++i) {
        const int8_t qv = static_cast<int8_t>(int(rng() % 15) - 7);
        dst_q[i] = qv;
        raw_q[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(h * 64 + i)] = qv;
      }
    }
  }
}

void verify_exact_case(DenseCompute &dc, int type, ActMode mode, int N, int K,
                       const std::vector<int> &m_list, int row_stride,
                       const std::string &tag) {
  const auto h_w = make_dense_weights(type, N, K, 100u + static_cast<uint32_t>(N ^ K ^ type));
  DevBuf<uint8_t> d_w(h_w);
  const int max_m = *std::max_element(m_list.begin(), m_list.end());
  std::vector<Q8Pair> h_x;
  std::vector<int8_t> raw_q;
  std::vector<float> d_k32, d_k64;
  make_exact_q8_acts(max_m, K, mode, 500u + static_cast<uint32_t>(K ^ int(mode)),
                     h_x, raw_q, d_k32, d_k64);
  DevBuf<Q8Pair> d_x(h_x);
  DevBuf<float> d_y(static_cast<size_t>(max_m) * static_cast<size_t>(N));
  std::vector<float> h_y(static_cast<size_t>(max_m) * static_cast<size_t>(N));

  // Save M=1 outputs for every token 0..min(max_m,16)-1 to assert 0-ULP decode/verify parity.
  const int parity_m = std::min(max_m, 16);
  std::vector<float> m1_ref(static_cast<size_t>(parity_m) * static_cast<size_t>(N));
  const int k_steps = K / 64;
  for (int t = 0; t < parity_m; ++t) {
    cu_check(cudaMemset(d_y.ptr, 0xFF, static_cast<size_t>(N) * sizeof(float)), "memset m1");
    dc.matmul_q8(type, d_w.ptr, nullptr, d_x.ptr + size_t(t) * size_t(k_steps),
                 d_y.ptr, nullptr, 1, N, K, N, 0, mode, false, nullptr);
    cu_check(cudaMemcpy(m1_ref.data() + size_t(t) * size_t(N), d_y.ptr,
                        static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost),
             "D2H m1");
  }

  const size_t rg_bytes = static_cast<size_t>(K / 128) * static_cast<size_t>(tile_bytes(type));
  double max_diff = 0.0;
  for (int M : m_list) {
    cu_check(cudaMemset(d_y.ptr, 0xFF, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float)),
             "memset M");
    dc.matmul_q8(type, d_w.ptr, nullptr, d_x.ptr, d_y.ptr, nullptr, M, N, K, N, 0,
                 mode, false, nullptr);
    cu_check(cudaMemcpy(h_y.data(), d_y.ptr,
                        static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "D2H M");

    // 1) Finite check across all outputs + 0-ULP bit-exact parity for M <= 16 vs M=1!
    for (size_t i = 0; i < static_cast<size_t>(M) * static_cast<size_t>(N); ++i) {
      require(std::isfinite(h_y[i]), tag + " M=" + std::to_string(M) + " non-finite output");
    }
    if (M <= 16) {
      const int cmp = std::memcmp(h_y.data(), m1_ref.data(),
                                  static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
      require(cmp == 0, tag + " M=" + std::to_string(M) + " failed 0-ULP bit-exact parity vs M=1");
    }

    // 2) Independent host integer-exact reference check (sampled by row_stride across rows).
    const int tok_step = (M > 32) ? 7 : 1;
    for (int t = 0; t < M; t += tok_step) {
      const int8_t *qt = raw_q.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
      const float *dk32 = d_k32.data() + static_cast<size_t>(t) * static_cast<size_t>(K / 32);
      const float *dk64 = d_k64.data() + static_cast<size_t>(t) * static_cast<size_t>(k_steps);
      for (int r = 0; r < N; r += row_stride) {
        const uint8_t *rg_ptr = h_w.data() + static_cast<size_t>(r / 16) * rg_bytes;
        const double expected = (mode == ActMode::A64)
                                    ? dot_row_a64(rg_ptr, type, r % 16, K, dc.books(), qt, dk64)
                                    : dot_row_a32(rg_ptr, type, r % 16, K, dc.books(), qt, dk32);
        const float got = h_y[static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(r)];
        max_diff = std::max(max_diff, std::fabs(expected - static_cast<double>(got)));
      }
      // Also always verify the very last row (N - 1) and boundary row 15.
      for (int r : {std::min(15, N - 1), N - 1}) {
        const uint8_t *rg_ptr = h_w.data() + static_cast<size_t>(r / 16) * rg_bytes;
        const double expected = (mode == ActMode::A64)
                                    ? dot_row_a64(rg_ptr, type, r % 16, K, dc.books(), qt, dk64)
                                    : dot_row_a32(rg_ptr, type, r % 16, K, dc.books(), qt, dk32);
        const float got = h_y[static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(r)];
        max_diff = std::max(max_diff, std::fabs(expected - static_cast<double>(got)));
      }
    }
  }
  require(max_diff == 0.0, tag + " int_max_diff=" + std::to_string(max_diff));
  std::printf("  PASS %-32s type=%d act=%s N=%5d K=%5d int_max_diff=%.0f (0-ULP M=1..16 verified)\n",
              tag.c_str(), type, mode == ActMode::A64 ? "a64" : "a32", N, K, max_diff);
}

void test_cold_cuda_graph_capture_and_replay() {
  constexpr int N = 6656;
  constexpr int K = 19968;
  // Fresh DenseCompute instance: cold prepare() inside stream capture must add 0 extra nodes.
  DenseCompute dc(defaults_zero);
  const auto h_w = make_dense_weights(FROST4, N, K, 9001u);
  DevBuf<uint8_t> d_w(h_w);
  std::vector<Q8Pair> h_x;
  std::vector<int8_t> raw_q;
  std::vector<float> d32, d64;
  make_exact_q8_acts(8, K, ActMode::A64, 9002u, h_x, raw_q, d32, d64);
  DevBuf<Q8Pair> d_x(h_x);
  DevBuf<bf> d_y_eager(size_t(8) * N);
  DevBuf<bf> d_y_graph(size_t(8) * N);

  cudaStream_t st{};
  cu_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "create stream");

  for (int M : {1, 8}) {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cu_check(cudaMemsetAsync(d_y_graph.ptr, 0, size_t(M) * N * sizeof(bf), st), "zero graph out");
    cu_check(cudaStreamSynchronize(st), "sync pre capture");

    cu_check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    dc.matmul_q8(FROST4, d_w.ptr, nullptr, d_x.ptr, d_y_graph.ptr, nullptr, M, N, K, N, 0,
                 ActMode::A64, true, st);
    cu_check(cudaStreamEndCapture(st, &graph), "end capture");

    size_t nodes = 0;
    cu_check(cudaGraphGetNodes(graph, nullptr, &nodes), "get graph nodes");
    require(nodes == 1, "cold CUDA Graph capture must contain exactly 1 kernel node (0 upload nodes)");

    cu_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
    for (int rep = 0; rep < 3; ++rep) {
      cu_check(cudaGraphLaunch(exec, st), "replay graph");
    }
    cu_check(cudaStreamSynchronize(st), "sync graph");

    // Compare replay output bit-for-bit against eager execution.
    cu_check(cudaMemsetAsync(d_y_eager.ptr, 0, size_t(M) * N * sizeof(bf), st), "zero eager out");
    dc.matmul_q8(FROST4, d_w.ptr, nullptr, d_x.ptr, d_y_eager.ptr, nullptr, M, N, K, N, 0,
                 ActMode::A64, true, st);
    cu_check(cudaStreamSynchronize(st), "sync eager");

    std::vector<uint16_t> g_out(size_t(M) * N), e_out(size_t(M) * N);
    cu_check(cudaMemcpy(g_out.data(), d_y_graph.ptr, size_t(M) * N * sizeof(bf), cudaMemcpyDeviceToHost), "D2H g");
    cu_check(cudaMemcpy(e_out.data(), d_y_eager.ptr, size_t(M) * N * sizeof(bf), cudaMemcpyDeviceToHost), "D2H e");
    require(g_out == e_out, "CUDA Graph replay mismatch vs eager at M=" + std::to_string(M));

    cu_check(cudaGraphExecDestroy(exec), "destroy exec");
    cu_check(cudaGraphDestroy(graph), "destroy graph");
  }
  cu_check(cudaStreamDestroy(st), "destroy stream");
  std::puts("  PASS cold CUDA Graph capture + 3x replay (M=1, M=8, 1 node, 0-ULP vs eager)");
}

void test_dense_ffn_and_tp2_shard_equivalence() {
  constexpr int D = 6656;
  constexpr int FF = 19968;
  DenseCompute dc(defaults_zero);
  const auto h_g = make_dense_weights(FROST3, FF, D, 3001u);
  const auto h_u = make_dense_weights(FROST3, FF, D, 3002u);
  const auto h_d = make_dense_weights(FROST4, D, FF, 3003u);

  DevBuf<uint8_t> d_g(h_g), d_u(h_u), d_d(h_d);
  // Also slice TP2 shards (FF/2 = 9984): rank 0 = [0..9984), rank 1 = [9984..19968).
  const auto h_g0 = slice_dense_matrix(h_g.data(), FROST3, FF, D, 0, FF / 2, 0, D);
  const auto h_g1 = slice_dense_matrix(h_g.data(), FROST3, FF, D, FF / 2, FF / 2, 0, D);
  const auto h_u0 = slice_dense_matrix(h_u.data(), FROST3, FF, D, 0, FF / 2, 0, D);
  const auto h_u1 = slice_dense_matrix(h_u.data(), FROST3, FF, D, FF / 2, FF / 2, 0, D);
  const auto h_d0 = slice_dense_matrix(h_d.data(), FROST4, D, FF, 0, D, 0, FF / 2);
  const auto h_d1 = slice_dense_matrix(h_d.data(), FROST4, D, FF, 0, D, FF / 2, FF / 2);
  DevBuf<uint8_t> d_g0(h_g0), d_g1(h_g1), d_u0(h_u0), d_u1(h_u1), d_d0(h_d0), d_d1(h_d1);

  std::mt19937 rng(4242);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<bf> h_x(size_t(16) * D);
  for (auto &v : h_x) v = __float2bfloat16_rn(nd(rng));
  DevBuf<bf> d_x(h_x);

  const size_t ws_bytes = 24ULL << 20;
  DevBuf<char> scratch(ws_bytes);
  DevBuf<float> y_tp1_m8(size_t(8) * D), y_tp1_m1(size_t(1) * D);
  DevBuf<float> y_r0(size_t(8) * D), y_r1(size_t(8) * D);
  DevBuf<bf> y_bf16_m16(size_t(16) * D), y_bf16_m1(size_t(1) * D);

  glimmer::linear::Weight wg{{FF, D, 0, FROST3}, d_g.ptr, nullptr, nullptr};
  glimmer::linear::Weight wu{{FF, D, 0, FROST3}, d_u.ptr, nullptr, nullptr};
  glimmer::linear::Weight wd{{D, FF, 0, FROST4}, d_d.ptr, nullptr, nullptr};

  // 1) Full FFN FROST3.5: M=1 vs M=8/M=16 exact 0-ULP parity on BF16 and FP32!
  dc.run_dense_ffn(wg, wu, wd, d_x.ptr, 8, true, nullptr, y_tp1_m8.ptr, scratch.ptr, ws_bytes, nullptr);
  dc.run_dense_ffn(wg, wu, wd, d_x.ptr, 1, true, nullptr, y_tp1_m1.ptr, scratch.ptr, ws_bytes, nullptr);
  dc.run_dense_ffn(wg, wu, wd, d_x.ptr, 16, true, y_bf16_m16.ptr, nullptr, scratch.ptr, ws_bytes, nullptr);
  dc.run_dense_ffn(wg, wu, wd, d_x.ptr, 1, true, y_bf16_m1.ptr, nullptr, scratch.ptr, ws_bytes, nullptr);
  cu_check(cudaDeviceSynchronize(), "sync ffn");

  std::vector<float> f_m8(size_t(8) * D), f_m1(D);
  std::vector<uint16_t> b_m16(size_t(16) * D), b_m1(D);
  cu_check(cudaMemcpy(f_m8.data(), y_tp1_m8.ptr, f_m8.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f8");
  cu_check(cudaMemcpy(f_m1.data(), y_tp1_m1.ptr, f_m1.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f1");
  cu_check(cudaMemcpy(b_m16.data(), y_bf16_m16.ptr, b_m16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H b16");
  cu_check(cudaMemcpy(b_m1.data(), y_bf16_m1.ptr, b_m1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H b1");

  for (float v : f_m8) require(std::isfinite(v), "FFN FP32 non-finite");
  require(std::memcmp(f_m8.data(), f_m1.data(), D * sizeof(float)) == 0,
          "Full FFN FP32 M=1 vs M=8 row0 must be 0-ULP bit-exact");
  require(std::memcmp(b_m16.data(), b_m1.data(), D * sizeof(uint16_t)) == 0,
          "Full FFN BF16 M=1 vs M=16 row0 must be 0-ULP bit-exact");

  // 2) TP2 FFN equivalence: rank0(FF/2) + rank1(FF/2) == TP1(FF) (within tiny FP32 Split-K rounding)!
  glimmer::linear::Weight wg0{{FF / 2, D, 0, FROST3}, d_g0.ptr, nullptr, nullptr};
  glimmer::linear::Weight wu0{{FF / 2, D, 0, FROST3}, d_u0.ptr, nullptr, nullptr};
  glimmer::linear::Weight wd0{{D, FF / 2, 0, FROST4}, d_d0.ptr, nullptr, nullptr};
  glimmer::linear::Weight wg1{{FF / 2, D, 0, FROST3}, d_g1.ptr, nullptr, nullptr};
  glimmer::linear::Weight wu1{{FF / 2, D, 0, FROST3}, d_u1.ptr, nullptr, nullptr};
  glimmer::linear::Weight wd1{{D, FF / 2, 0, FROST4}, d_d1.ptr, nullptr, nullptr};

  dc.run_dense_ffn(wg0, wu0, wd0, d_x.ptr, 8, true, nullptr, y_r0.ptr, scratch.ptr, ws_bytes, nullptr);
  dc.run_dense_ffn(wg1, wu1, wd1, d_x.ptr, 8, true, nullptr, y_r1.ptr, scratch.ptr, ws_bytes, nullptr);
  cu_check(cudaDeviceSynchronize(), "sync tp2");

  std::vector<float> hr0(size_t(8) * D), hr1(size_t(8) * D);
  cu_check(cudaMemcpy(hr0.data(), y_r0.ptr, hr0.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H r0");
  cu_check(cudaMemcpy(hr1.data(), y_r1.ptr, hr1.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H r1");

  double sum_sq_ref = 0.0;
  double sum_sq_err = 0.0;
  double max_abs = 0.0;
  for (size_t i = 0; i < f_m8.size(); ++i) {
    const double r0 = static_cast<double>(hr0[i]);
    const double r1 = static_cast<double>(hr1[i]);
    const double tp2 = r0 + r1;
    const double ref = static_cast<double>(f_m8[i]);
    const double err = std::fabs(tp2 - ref);
    sum_sq_ref += ref * ref;
    sum_sq_err += err * err;
    max_abs = std::max(max_abs, err);
  }
  const double rms_ref = std::sqrt(sum_sq_ref / static_cast<double>(f_m8.size()));
  const double max_rel = max_abs / std::max(1.0, rms_ref);
  const double l2_rel = std::sqrt(sum_sq_err / std::max(1.0, sum_sq_ref));
  require(max_rel < 1e-5 && l2_rel < 1e-6,
          "TP2 FFN sum deviates from TP1: max_rel_rms=" + std::to_string(max_rel) +
              " l2_rel=" + std::to_string(l2_rel));

  // 3) glimmer::linear::Job dispatch test (dual direct gate/up + down + fused j.swiglu).
  DevBuf<bf> zg(size_t(8) * FF), zu(size_t(8) * FF), zglu(size_t(8) * FF), zout(size_t(8) * D);
  glimmer::linear::Job j_gu{};
  j_gu.m = 8;
  j_gu.x = d_x.ptr;
  j_gu.count = 2;
  j_gu.w[0] = wg;
  j_gu.w[1] = wu;
  j_gu.direct[0] = zg.ptr;
  j_gu.direct[1] = zu.ptr;
  dc.run(j_gu, scratch.ptr, ws_bytes, nullptr);

  glimmer::linear::Job j_glu{};
  j_glu.m = 8;
  j_glu.x = d_x.ptr;
  j_glu.count = 2;
  j_glu.w[0] = wg;
  j_glu.w[1] = wu;
  j_glu.swiglu = true;
  j_glu.single_silu = true;
  j_glu.rounded = zglu.ptr;
  dc.run(j_glu, scratch.ptr, ws_bytes, nullptr);

  glimmer::linear::Job j_dn{};
  j_dn.m = 8;
  j_dn.x = zglu.ptr;
  j_dn.count = 1;
  j_dn.w[0] = wd;
  j_dn.rounded = zout.ptr;
  dc.run(j_dn, scratch.ptr, ws_bytes, nullptr);
  cu_check(cudaDeviceSynchronize(), "sync job dispatch");

  std::vector<bf> h_zout(size_t(8) * D);
  cu_check(cudaMemcpy(h_zout.data(), zout.ptr, h_zout.size() * sizeof(bf), cudaMemcpyDeviceToHost), "D2H zout");
  for (bf v : h_zout) require(std::isfinite(__bfloat162float(v)), "Job dispatch output non-finite");

  std::printf("  PASS dense FFN FROST3.5 (M=1..16 0-ULP, TP2 rel_err=%.2e, Job dispatch)\n", max_rel);
}

} // namespace

int main(int argc, char **argv) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
    return 77;
  }
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--sanitizer") quick = true;
  }
  try {
    std::puts("=== Dense FROST SM86 Verification Suite ===");
    test_cold_cuda_graph_capture_and_replay();

    DenseCompute dc_free(defaults);
    DenseCompute dc_zero(defaults_zero);

    const std::vector<int> all_m = {1, 2, 8, 9, 16, 32, 49, 128};
    const std::vector<int> san_m = {1, 2, 8, 9, 16, 49};
    const auto &m_full = quick ? san_m : all_m;

    // 1) Exhaustive boundary shapes (every single row checked) across FREE, ZERO, FROST4.
    verify_exact_case(dc_free, FROST3, ActMode::A32, 16, 128, all_m, 1, "edge_16x128_FREE");
    verify_exact_case(dc_zero, FROST3, ActMode::A32, 48, 256, all_m, 1, "edge_48x256_ZERO");
    verify_exact_case(dc_free, FROST4, ActMode::A64, 48, 256, all_m, 1, "edge_48x256_FROST4");

    // 2) Full Muse-Glimmer-1.5-30B shapes: gate/up [19968, 6656] and down [6656, 19968].
    verify_exact_case(dc_free, FROST3, ActMode::A32, 19968, 6656, m_full, 257, "glimmer_gu_19968x6656_FREE");
    verify_exact_case(dc_zero, FROST3, ActMode::A32, 19968, 6656, m_full, 257, "glimmer_gu_19968x6656_ZERO");
    verify_exact_case(dc_free, FROST4, ActMode::A32, 19968, 6656, m_full, 257, "glimmer_gu_19968x6656_FROST4");
    verify_exact_case(dc_zero, FROST3, ActMode::A64, 6656, 19968, m_full, 127, "glimmer_dn_6656x19968_ZERO");
    verify_exact_case(dc_free, FROST4, ActMode::A64, 6656, 19968, m_full, 127, "glimmer_dn_6656x19968_FROST4");

    // 3) TP2 (9984) and TP4 (4992) shards.
    verify_exact_case(dc_zero, FROST3, ActMode::A32, 9984, 6656, m_full, 127, "tp2_gu_9984x6656_ZERO");
    verify_exact_case(dc_free, FROST4, ActMode::A64, 6656, 9984, m_full, 127, "tp2_dn_6656x9984_FROST4");
    verify_exact_case(dc_free, FROST4, ActMode::A64, 6656, 4992, m_full, 127, "tp4_dn_6656x4992_FROST4");

    // 4) End-to-end dense FFN FROST3.5 + TP2 partial sum equivalence + Job dispatch.
    test_dense_ffn_and_tp2_shard_equivalence();

    std::puts("ALL DENSE FROST GPU TESTS PASSED (int_max_diff=0, 0-ULP M=1..16, Graph clean)");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
