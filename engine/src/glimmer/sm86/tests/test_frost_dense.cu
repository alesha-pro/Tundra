// SPDX-License-Identifier: MIT
#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/kernels/frost_dense.cuh"
#include "glimmer/tp/norm_exchange.hpp"
#include "runner/kv_policy.hpp"
#include "runner/runner_policy.hpp"
#include "runner/runner_kernels.cuh"
#include "strata/quant/frost_dense_ref.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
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
  std::string m_str;
  for (size_t i = 0; i < m_list.size(); ++i) {
    if (i) m_str += ",";
    m_str += std::to_string(m_list[i]);
  }
  const std::string row_cov = (row_stride == 1)
                                  ? "rows=all"
                                  : ("row_stride=" + std::to_string(row_stride) + "+{15,N-1}");
  std::printf("  PASS %-32s type=%d act=%s N=%5d K=%5d int_max_diff=%.0f (0-ULP M={%s}, %s)\n",
              tag.c_str(), type, mode == ActMode::A64 ? "a64" : "a32", N, K, max_diff,
              m_str.c_str(), row_cov.c_str());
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
  j_dn.frost_a64 = true;
  j_dn.rounded = zout.ptr;
  dc.run(j_dn, scratch.ptr, ws_bytes, nullptr);
  cu_check(cudaDeviceSynchronize(), "sync job dispatch");

  std::vector<bf> h_zout(size_t(8) * D);
  cu_check(cudaMemcpy(h_zout.data(), zout.ptr, h_zout.size() * sizeof(bf), cudaMemcpyDeviceToHost), "D2H zout");
  for (bf v : h_zout) require(std::isfinite(__bfloat162float(v)), "Job dispatch output non-finite");

  std::printf("  PASS dense FFN FROST3.5 (FP32 M=1 vs M=8 row0 & BF16 M=1 vs M=16 row0 0-ULP, TP2 rel_err=%.2e, Job dispatch)\n", max_rel);
}

// Regression test for Fix 5: TP3 down/gate collision shape N=6656, K=6656.
// Explicit j.frost_a64 must select A64 vs A32 deterministically even when K==6656.
void test_explicit_frost_a64_tp3_collision() {
  constexpr int N = 6656;
  constexpr int K = 6656;
  constexpr int M = 4;
  DenseCompute dc(defaults_zero);
  const auto h_w = make_dense_weights(FROST3, N, K, 7771u);
  DevBuf<uint8_t> d_w(h_w);

  // Build activations with stark scale contrast between first and second 32 elements of each K64
  // block (first 32 huge, second 32 tiny), so A32 and A64 quantization genuinely differ.
  std::vector<bf> h_x(size_t(M) * K);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) {
      const float v = ((k & 63) < 32) ? (64.0f * (((m + k) & 1) ? 1.0f : -1.0f))
                                      : (0.0625f * (((m + k) & 1) ? 1.0f : -1.0f));
      h_x[size_t(m) * K + size_t(k)] = __float2bfloat16_rn(v);
    }
  }
  DevBuf<bf> d_x(h_x);
  DevBuf<float> d_y_a32(size_t(M) * N), d_y_a64(size_t(M) * N);
  DevBuf<char> scratch(8ULL << 20);

  glimmer::linear::Weight wt{{N, K, 0, FROST3}, d_w.ptr, nullptr, nullptr};
  glimmer::linear::Job j{};
  j.m = M;
  j.x = d_x.ptr;
  j.count = 1;
  j.w[0] = wt;
  j.out = d_y_a32.ptr;
  j.frost_a64 = false;
  dc.run(j, scratch.ptr, 8ULL << 20, nullptr);

  j.out = d_y_a64.ptr;
  j.frost_a64 = true;
  dc.run(j, scratch.ptr, 8ULL << 20, nullptr);
  cu_check(cudaDeviceSynchronize(), "sync tp3 collision");

  std::vector<float> ya32(size_t(M) * N), ya64(size_t(M) * N);
  cu_check(cudaMemcpy(ya32.data(), d_y_a32.ptr, ya32.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H a32");
  cu_check(cudaMemcpy(ya64.data(), d_y_a64.ptr, ya64.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H a64");
  double max_delta = 0.0;
  for (size_t i = 0; i < ya32.size(); ++i) {
    require(std::isfinite(ya32[i]) && std::isfinite(ya64[i]), "TP3 collision output non-finite");
    max_delta = std::max(max_delta, std::fabs(double(ya32[i]) - double(ya64[i])));
  }
  require(max_delta > 1.0, "Explicit frost_a64=true vs false must diverge under K32/K64 scale contrast at K=6656");

  // Guard: j.frost_a64 && j.swiglu must throw.
  bool threw = false;
  try {
    glimmer::linear::Job bad = j;
    bad.count = 2;
    bad.w[1] = wt;
    bad.swiglu = true;
    bad.out = nullptr;
    bad.rounded = d_x.ptr;
    dc.run(bad, scratch.ptr, 8ULL << 20, nullptr);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  require(threw, "frost_a64 && swiglu must reject invalid job");
  std::printf("  PASS explicit frost_a64 TP3 6656x6656 separation (max_delta=%.2f)\n", max_delta);
}

// P1-8 Production Regression #1: Exercises the EXACT production select_sum_norm_action()
// dispatch used by Rank::sum_norm(). Verifies:
//  (a) Legacy non-gathered TP2 + FROST FFN (M=16, BF16 wire, GLIMMER_SUM_NORM=1) routes to
//      LegacyFusedCommSumNorm (SUM call counter == 2 across both ranks, ignores poisoned branch).
//  (b) Negative sentinel check: FallbackNorm reading d_branch_poison produces NaN, proving a
//      reverted early-return bug (skipping LegacyFusedCommSumNorm) immediately breaks this test!
//  (c) TP1 + FROST FFN routes to FallbackNorm (skipping GGUF pre-quant) while TP1 non-FROST
//      routes to GgufNativeNorm.
void test_fuse_sum_poisoned_branch_with_frost() {
  constexpr int M = 16;
  constexpr int H = 6656;

  // Verify production Rank::sum_norm dispatch table directly.
  {
    glimmer::SumNormDispatchInput legacy_tp2_frost{};
    legacy_tp2_frost.op = glimmer::target::Op::o;
    legacy_tp2_frost.m = M;
    legacy_tp2_frost.n = 2;
    legacy_tp2_frost.na = 2;
    legacy_tp2_frost.use_gathered_tp = false;
    legacy_tp2_frost.head_ggml = true;
    legacy_tp2_frost.has_frost_ffn = true;
    legacy_tp2_frost.has_native_gguf = true;
    legacy_tp2_frost.fused_comm_enabled = true;
    require(glimmer::select_sum_norm_action(legacy_tp2_frost) == glimmer::SumNormAction::LegacyFusedCommSumNorm,
            "P1-8: legacy non-gathered TP2 + FROST O must dispatch LegacyFusedCommSumNorm");

    glimmer::SumNormDispatchInput tp1_frost = legacy_tp2_frost;
    tp1_frost.n = 1;
    tp1_frost.na = 1;
    tp1_frost.fused_comm_enabled = false;
    require(glimmer::select_sum_norm_action(tp1_frost) == glimmer::SumNormAction::FallbackNorm,
            "P1-8: TP1 + FROST O must skip GGUF pre-quant norm");

    glimmer::SumNormDispatchInput tp1_gguf = tp1_frost;
    tp1_gguf.has_frost_ffn = false;
    require(glimmer::select_sum_norm_action(tp1_gguf) == glimmer::SumNormAction::GgufNativeNorm,
            "P1-8: TP1 non-FROST O must dispatch GgufNativeNorm");
  }

  glimmer::comm::Group grp;
  require(grp.init({0, 0}, false, /*shared=*/true), "init 2-rank shared comm::Group");

  cudaStream_t st[2]{};
  for (int r = 0; r < 2; ++r) cu_check(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking), "stream");

  std::mt19937 rng(8801u);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<float> h_tmp0(size_t(M) * H), h_tmp1(size_t(M) * H);
  std::vector<bf> h_res(size_t(M) * H), h_post(H), h_pre(H);
  std::vector<bf> h_poison(size_t(M) * H, __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN()));
  for (size_t i = 0; i < h_tmp0.size(); ++i) {
    h_tmp0[i] = nd(rng);
    h_tmp1[i] = nd(rng);
    h_res[i] = __float2bfloat16_rn(nd(rng));
  }
  for (int c = 0; c < H; ++c) {
    h_post[c] = __float2bfloat16_rn(0.1f * nd(rng));
    h_pre[c] = __float2bfloat16_rn(0.1f * nd(rng));
  }

  DevBuf<float> d_tmp0(h_tmp0), d_tmp1(h_tmp1);
  DevBuf<bf> d_res0(h_res), d_res1(h_res), d_res_neg(h_res);
  DevBuf<bf> d_out0(size_t(M) * H), d_out1(size_t(M) * H), d_out_neg(size_t(M) * H);
  DevBuf<bf> d_post(h_post), d_pre(h_pre);
  DevBuf<bf> d_branch_poison(h_poison);

  // Verify the poison sentinel itself truly poisons target::norm if FallbackNorm were taken!
  glimmer::target::norm(M, d_res_neg.ptr, d_branch_poison.ptr, d_post.ptr, d_pre.ptr,
                        d_out_neg.ptr, glimmer::target::Quant{}, false, st[0]);
  cu_check(cudaStreamSynchronize(st[0]), "sync poison probe");
  std::vector<bf> h_neg(size_t(M) * H);
  cu_check(cudaMemcpy(h_neg.data(), d_out_neg.ptr, h_neg.size() * sizeof(bf), cudaMemcpyDeviceToHost), "D2H neg");
  bool saw_nan = false;
  for (int c = 0; c < H; ++c) {
    if (std::isnan(__bfloat162float(h_neg[size_t(c)]))) { saw_nan = true; break; }
  }
  require(saw_nan, "P1-8: poisoned branch sentinel must poison FallbackNorm output");

  // Execute production dispatch for both ranks using select_sum_norm_action().
  int sum_norm_calls[2] = {0, 0};
  auto run_rank = [&](int r, float* d_tmp, bf* d_res, bf* d_out) {
    cu_check(cudaSetDevice(0), "dev");
    glimmer::SumNormDispatchInput din{};
    din.op = glimmer::target::Op::o;
    din.m = M;
    din.n = 2;
    din.na = 2;
    din.use_gathered_tp = false;
    din.head_ggml = true;
    din.has_frost_ffn = true;
    din.has_native_gguf = true;
    din.fused_comm_enabled = true;
    const auto act = glimmer::select_sum_norm_action(din);
    if (act == glimmer::SumNormAction::LegacyFusedCommSumNorm) {
      ++sum_norm_calls[r];
      cu_check(glimmer::comm::sum_norm(
                   grp[r], d_tmp, {d_res, d_out, d_post.ptr, d_pre.ptr, {}, false}, st[r]),
               "sum_norm");
    } else {
      glimmer::target::norm(M, d_res, d_branch_poison.ptr, d_post.ptr, d_pre.ptr,
                            d_out, glimmer::target::Quant{}, false, st[r]);
    }
    cu_check(cudaStreamSynchronize(st[r]), "sync");
  };

  std::thread t0(run_rank, 0, d_tmp0.ptr, d_res0.ptr, d_out0.ptr);
  std::thread t1(run_rank, 1, d_tmp1.ptr, d_res1.ptr, d_out1.ptr);
  t0.join();
  t1.join();
  require(sum_norm_calls[0] == 1 && sum_norm_calls[1] == 1,
          "P1-8: both ranks must execute LegacyFusedCommSumNorm (count==1 each)");
  require(grp.healthy(), "shared comm::Group healthy after sum_norm");

  std::vector<bf> h_out0(size_t(M) * H), h_out1(size_t(M) * H);
  cu_check(cudaMemcpy(h_out0.data(), d_out0.ptr, h_out0.size() * sizeof(bf), cudaMemcpyDeviceToHost), "D2H o0");
  cu_check(cudaMemcpy(h_out1.data(), d_out1.ptr, h_out1.size() * sizeof(bf), cudaMemcpyDeviceToHost), "D2H o1");
  require(std::memcmp(h_out0.data(), h_out1.data(), h_out0.size() * sizeof(bf)) == 0,
          "rank 0 and rank 1 sum_norm outputs must match bit-for-bit");

  double sum_sq = 0.0;
  std::vector<float> br(H);
  for (int c = 0; c < H; ++c) {
    const float a = __bfloat162float(__float2bfloat16_rn(h_tmp0[c]));
    const float b = __bfloat162float(__float2bfloat16_rn(h_tmp1[c]));
    br[c] = __bfloat162float(__float2bfloat16_rn(a + b));
    sum_sq += double(br[c]) * double(br[c]);
  }
  const float inv1 = 1.0f / std::sqrt(float(sum_sq / H) + 1e-8f);
  double sum_sq2 = 0.0;
  std::vector<float> res_new(H);
  for (int c = 0; c < H; ++c) {
    const float g = __bfloat162float(__float2bfloat16_rn(__bfloat162float(h_post[c]) + 1.0f));
    const float y = __bfloat162float(__float2bfloat16_rn(br[c] * inv1 * g));
    res_new[c] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(h_res[c]) + y));
    sum_sq2 += double(res_new[c]) * double(res_new[c]);
  }
  const float inv2 = 1.0f / std::sqrt(float(sum_sq2 / H) + 1e-5f);
  double max_err = 0.0;
  for (int c = 0; c < H; ++c) {
    const float g2 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(h_pre[c]) + 1.0f));
    const float exp_v = __bfloat162float(__float2bfloat16_rn(res_new[c] * inv2 * g2));
    const float got_v = __bfloat162float(h_out0[c]);
    require(std::isfinite(got_v), "sum_norm output non-finite");
    max_err = std::max(max_err, std::fabs(double(got_v) - double(exp_v)));
  }
  require(max_err < 2e-2, "sum_norm row 0 diverged from CPU ref: max_err=" + std::to_string(max_err));

  DenseCompute dc(defaults_zero);
  const auto h_w = make_dense_weights(FROST3, 256, H, 8802u);
  DevBuf<uint8_t> d_w(h_w);
  DevBuf<bf> d_gate(size_t(M) * 256);
  DevBuf<char> scratch(8ULL << 20);
  glimmer::linear::Job j{};
  j.m = M;
  j.x = d_out0.ptr;
  j.count = 1;
  j.w[0] = glimmer::linear::Weight{{256, H, 0, FROST3}, d_w.ptr, nullptr, nullptr};
  j.rounded = d_gate.ptr;
  j.frost_a64 = false;
  dc.run(j, scratch.ptr, 8ULL << 20, st[0]);
  cu_check(cudaStreamSynchronize(st[0]), "sync frost gate");
  std::vector<bf> h_gate(size_t(M) * 256);
  cu_check(cudaMemcpy(h_gate.data(), d_gate.ptr, h_gate.size() * sizeof(bf), cudaMemcpyDeviceToHost), "D2H gate");
  for (bf v : h_gate) require(std::isfinite(__bfloat162float(v)), "FROST gate output after sum_norm non-finite");

  for (int r = 0; r < 2; ++r) cu_check(cudaStreamDestroy(st[r]), "destroy stream");
  std::printf("  PASS P1-8 production sum_norm dispatch + poisoned-branch FROST (M=16 BF16, max_err=%.4f)\n", max_err);
}

// P1-8 Production Regression #2: Exercises the EXACT production transfer_swa_history_impl()
// used by Rank::transfer() across ALL 39 local SWA layers of a legacy TP4 rank (cfg.heads=8):
// 4096 -> snapshot [0, 1024) -> wrap ring to 4096 -> restore [0, 1024) + suffix [1024, 1056).
// Also checks TP3 rank 1 (cfg.heads=0, null keys/values) performs zero copies without crashing.
void test_tp4_swa_snapshot_restore_4096_to_1024() {
  require(glimmer::owned_kv_groups(0) == 0, "TP3 rank1 groups=0");
  require(glimmer::owned_kv_groups(8) == 1, "legacy TP4 groups=1");
  require(glimmer::owned_kv_groups(16) == 1, "TP2 groups=1");
  require(glimmer::owned_kv_groups(32) == 2, "TP1 groups=2");

  constexpr int kLayers = 52;
  constexpr int unit = 32;
  constexpr int ring = glimmer::target::ring8 / unit; // 80 blocks
  const int block_bytes = int(sizeof(glimmer::target::KVBlock)); // 1 KV group for TP4 (heads=8)

  std::vector<std::unique_ptr<DevBuf<char>>> layer_bufs(kLayers);
  void* keys[kLayers]{};
  void* values[kLayers]{};
  int swa_count = 0;
  for (int l = 0; l < kLayers; ++l) {
    if (l % 4 != 3) {
      layer_bufs[l] = std::make_unique<DevBuf<char>>(size_t(ring) * size_t(block_bytes));
      keys[l] = layer_bufs[l]->ptr;
      ++swa_count;
    }
  }
  require(swa_count == 39, "expected 39 local SWA layers");

  auto make_block = [&](int layer, int blk_idx) {
    std::vector<uint8_t> b(static_cast<size_t>(block_bytes));
    for (size_t i = 0; i < b.size(); ++i) {
      b[i] = static_cast<uint8_t>((layer * 53 + blk_idx * 37 + int(i * 13)) & 0xFF);
    }
    return b;
  };

  auto gpu_copy = [](void* dst, const void* src, size_t bytes, bool is_restore) {
    cu_check(cudaMemcpy(dst, src, bytes, is_restore ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost),
             is_restore ? "H2D swa restore" : "D2H swa snap");
  };

  // Phase 1: Populate prefix [0, 1024) on all 39 SWA rings and snapshot via production transfer_swa_history_impl.
  for (int l = 0; l < kLayers; ++l) {
    if (l % 4 == 3) continue;
    for (int blk = 0; blk < 1024 / unit; ++blk) {
      auto b = make_block(l, blk);
      cu_check(cudaMemcpy(layer_bufs[l]->ptr + size_t(blk % ring) * size_t(block_bytes),
                          b.data(), b.size(), cudaMemcpyHostToDevice),
               "H2D prefix");
    }
  }
  std::vector<std::unique_ptr<char[]>> history;
  glimmer::transfer_swa_history_impl(
      /*cfg_heads=*/8, /*first_layer=*/0, /*end_layer=*/kLayers, /*split8=*/true,
      keys, values, /*cache=*/nullptr, history, 0, 1024, /*restore=*/false, gpu_copy);

  // Phase 2: Advance to 4096 tokens, completely overwriting ring slots [0..31] on all 39 SWA layers.
  for (int l = 0; l < kLayers; ++l) {
    if (l % 4 == 3) continue;
    for (int blk = 1024 / unit; blk < 4096 / unit; ++blk) {
      auto b = make_block(l, blk);
      cu_check(cudaMemcpy(layer_bufs[l]->ptr + size_t(blk % ring) * size_t(block_bytes),
                          b.data(), b.size(), cudaMemcpyHostToDevice),
               "H2D wrap");
    }
  }

  // Phase 3: Restore shared-1024 prefix via production transfer_swa_history_impl, then append suffix [1024, 1056).
  glimmer::transfer_swa_history_impl(
      /*cfg_heads=*/8, /*first_layer=*/0, /*end_layer=*/kLayers, /*split8=*/true,
      keys, values, /*cache=*/nullptr, history, 0, 1024, /*restore=*/true, gpu_copy);

  std::vector<uint8_t> got(static_cast<size_t>(block_bytes));
  for (int l = 0; l < kLayers; ++l) {
    if (l % 4 == 3) continue;
    auto suffix_blk = make_block(l, 999);
    cu_check(cudaMemcpy(layer_bufs[l]->ptr + size_t(32 % ring) * size_t(block_bytes),
                        suffix_blk.data(), suffix_blk.size(), cudaMemcpyHostToDevice),
             "H2D suffix");
    for (int blk = 0; blk < 32; ++blk) {
      cu_check(cudaMemcpy(got.data(), layer_bufs[l]->ptr + size_t(blk) * size_t(block_bytes),
                          got.size(), cudaMemcpyDeviceToHost),
               "D2H verify prefix");
      require(got == make_block(l, blk),
              "P1-8: TP4 SWA restored prefix mismatch at layer=" + std::to_string(l) +
                  " blk=" + std::to_string(blk));
    }
    cu_check(cudaMemcpy(got.data(), layer_bufs[l]->ptr + size_t(32) * size_t(block_bytes),
                        got.size(), cudaMemcpyDeviceToHost),
             "D2H verify suffix");
    require(got == suffix_blk, "P1-8: TP4 SWA suffix mismatch at layer=" + std::to_string(l));
  }

  // Phase 4: TP3 rank 1 (cfg_heads=0, null keys/values) performs 0 GPU copies without crashing.
  void* null_keys[kLayers]{};
  void* null_vals[kLayers]{};
  std::vector<std::unique_ptr<char[]>> empty_hist;
  int tp3_copies = 0;
  glimmer::transfer_swa_history_impl(
      /*cfg_heads=*/0, 0, kLayers, true, null_keys, null_vals, nullptr, empty_hist, 0, 1024, false,
      [&](void*, const void*, size_t, bool) { ++tp3_copies; });
  glimmer::transfer_swa_history_impl(
      /*cfg_heads=*/0, 0, kLayers, true, null_keys, null_vals, nullptr, empty_hist, 0, 1024, true,
      [&](void*, const void*, size_t, bool) { ++tp3_copies; });
  require(tp3_copies == 0, "P1-8: TP3 headless rank must copy 0 SWA arrays");
  std::puts("  PASS P1-8 production transfer_swa_history_impl TP4 (39 SWA layers, 4096->1024+suffix) & TP3 r1");
}

// P1-5 Production Kernel Regression: init_wide_prefill_pos barrier parity (2048/16 & non-zero cached prefix).
void test_wide_prefill_pos_kernel_parity() {
  using glimmer::runner_kernels::init_wide_prefill_pos;
  using glimmer::runner_kernels::kMaxWideSubs;
  DevBuf<glimmer::target::State> d_state(1);
  DevBuf<int> d_sub_pos(kMaxWideSubs);
  std::vector<int> h_sub(kMaxWideSubs);

  struct PosCase { int base; int rows; int sub_step; int alloc; bool expect_err; };
  const PosCase cases[] = {
      {0, 2048, 16, 4096, false},
      {1024, 2048, 16, 8192, false},
      {3072, 2048, 16, 8192, false},
      {512, 1024, 64, 4096, false},
      {2000, 2048, 16, 4000, true},
  };
  for (const auto& tc : cases) {
    const int num_sub = (tc.rows + tc.sub_step - 1) / tc.sub_step;
    require(num_sub <= kMaxWideSubs, "num_sub bound");
    for (int rep = 0; rep < 32; ++rep) {
      glimmer::target::State init{tc.base, 7, 0, 0};
      cu_check(cudaMemcpy(d_state.ptr, &init, sizeof(init), cudaMemcpyHostToDevice), "H2D state");
      cu_check(cudaMemset(d_sub_pos.ptr, 0xFF, size_t(kMaxWideSubs) * sizeof(int)), "clear sub_pos");
      init_wide_prefill_pos<<<1, kMaxWideSubs>>>(d_state.ptr, tc.rows, tc.sub_step, num_sub, tc.alloc, d_sub_pos.ptr);
      cu_check(cudaGetLastError(), "init_wide_prefill_pos launch");
      cu_check(cudaDeviceSynchronize(), "init_wide_prefill_pos sync");
      glimmer::target::State out{};
      cu_check(cudaMemcpy(&out, d_state.ptr, sizeof(out), cudaMemcpyDeviceToHost), "D2H state");
      cu_check(cudaMemcpy(h_sub.data(), d_sub_pos.ptr, size_t(num_sub) * sizeof(int), cudaMemcpyDeviceToHost),
               "D2H sub_pos");
      for (int s = 0; s < num_sub; ++s) {
        const int expected = tc.base + s * tc.sub_step;
        require(h_sub[size_t(s)] == expected,
                "P1-5: wide prefill sub_pos race/mismatch at sub=" + std::to_string(s) +
                    " got=" + std::to_string(h_sub[size_t(s)]) + " exp=" + std::to_string(expected));
      }
      if (tc.expect_err) {
        require(out.error == 1 && out.pos == tc.base && out.pending == 0,
                "P1-5: overflow must set error=1 and preserve pos");
      } else {
        require(out.error == 0 && out.pos == tc.base + tc.rows && out.pending == 0,
                "P1-5: final pos mismatch after wide prefill");
      }
    }
  }
  std::puts("  PASS P1-5 production init_wide_prefill_pos (2048/16, cached prefix, overflow, 32x stress)");
}

// P0-4 Memcheck Regression: GLIMMER_SIM_TP concat sizing on M=1,16 with empty draft (O & down 2D copies).
void test_sim_tp_concat_memcheck() {
  constexpr int H = 6656;
  constexpr int I = 19968;
  std::string err;
  require(!glimmer::validate_sim_tp_mode(2, 2, 1, /*fast_prefill=*/true, err),
          "P0-4: GLIMMER_SIM_TP must reject wide/fast_prefill");
  for (int sim : {2, 4}) {
    const int sim_attn = sim;
    require(glimmer::validate_sim_tp_mode(sim, sim_attn, 1, false, err), "P0-4: valid sim non-wide");
    const size_t row_elems = glimmer::rank_concat_row_elems(
        /*tiles=*/true, /*has_draft=*/false, I, 4096, 256, sim, sim_attn, H, I);
    constexpr int batch = 16;
    DevBuf<bf> d_concat(size_t(batch) * row_elems);
    DevBuf<bf> d_x(size_t(batch) * size_t(I));

    std::vector<bf> h_x(size_t(batch) * size_t(I));
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16_rn(float((i % 97) - 48) * 0.125f);
    cu_check(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * sizeof(bf), cudaMemcpyHostToDevice), "H2D sim x");

    for (int m : {1, 16}) {
      for (int width : {4096, I}) {
        const int ranks = (width == I) ? sim : sim_attn;
        const int k = width / ranks;
        for (int r = 0; r < ranks; ++r) {
          cu_check(cudaMemcpy2DAsync(d_concat.ptr, size_t(k) * sizeof(bf),
                                     d_x.ptr + size_t(r) * size_t(k), size_t(width) * sizeof(bf),
                                     size_t(k) * sizeof(bf), size_t(m), cudaMemcpyDeviceToDevice, nullptr),
                   "P0-4 sim concat 2D copy");
          cu_check(cudaDeviceSynchronize(), "P0-4 sim sync");
          std::vector<bf> got(size_t(m) * size_t(k));
          cu_check(cudaMemcpy(got.data(), d_concat.ptr, got.size() * sizeof(bf), cudaMemcpyDeviceToHost),
                   "P0-4 sim D2H");
          for (int row = 0; row < m; ++row) {
            const size_t src_off = size_t(row) * size_t(width) + size_t(r) * size_t(k);
            require(std::memcmp(got.data() + size_t(row) * size_t(k), h_x.data() + src_off,
                                size_t(k) * sizeof(bf)) == 0,
                    "P0-4 sim concat copy mismatch");
          }
        }
      }
    }
  }
  std::puts("  PASS P0-4 GLIMMER_SIM_TP concat sizing & 2D copies (sim=2/4, M=1/16, no-draft, wide rejected)");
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

    // 5) Production regression tests (ALWAYS run, including under --sanitizer!).
    test_explicit_frost_a64_tp3_collision();
    test_fuse_sum_poisoned_branch_with_frost();
    test_tp4_swa_snapshot_restore_4096_to_1024();
    test_wide_prefill_pos_kernel_parity();
    test_sim_tp_concat_memcheck();

    std::printf("ALL DENSE FROST GPU TESTS PASSED (int_max_diff=0, tested M={%s}, Graph+Regression clean)\n",
                quick ? "1,2,8,9,16,49" : "1,2,8,9,16,32,49,128");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
