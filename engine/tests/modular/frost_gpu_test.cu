// SPDX-License-Identifier: MIT
#include "../../src/q4_lite/frost_kernel.cuh"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace tundra::frost;
template <class T> T *device(const std::vector<T> &host) {
  T *ptr = nullptr;
  check(cudaMalloc(&ptr, host.size() * sizeof(T)));
  check(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T),
                   cudaMemcpyHostToDevice));
  return ptr;
}
// Check both K32 producer layouts. Use a small enough activation range that
// every intermediate integer sum is exactly representable as a float.
static double gate(int t, int n, std::mt19937 &rng, int tile,
                   const std::vector<Byte> &w, Byte *dw,
                   unsigned long long *ptr) {
  std::vector<Byte> decode_x(n * 32 * 72), prompt_x(n * 32 * 80);
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) {
    order[i] = n - i - 1;
    for (int j = 0; j < 64; ++j) {
      const int a = (i * 64 + j) * 36;
      const int b = (i * 32 + j / 2) * 80;
      const float d = float(1 << (i % 4));
      decode_x[a + 1] = 0x3c + 4 * (i % 4);
      std::memcpy(prompt_x.data() + b + 64 + 4 * (j % 2), &d, sizeof(d));
      for (int k = 0; k < 32; ++k) {
        Byte value = Byte(int(rng() % 64) - 32);
        decode_x[a + 4 + k] = value;
        prompt_x[b + (j % 2) * 32 + k] = value;
      }
    }
  }
  auto x = device(decode_x), q = device(prompt_x);
  auto start = device(std::vector<int>{0, n, n}),
       count = device(std::vector<int>{2}), tok = device(order);
  Groups groups{ptr, start, count, nullptr, tok};
  Prompt prompt{};
  prompt.ptr[0] = dw;
  prompt.start = start;
  prompt.tok = tok;
  prompt.count = 2;
  std::vector<float> y(n * 2048);
  auto out = device(y);
  double error = 0;
  for (int kind = 0; kind < 5; ++kind) {
    check(cudaMemset(out, 0xff, y.size() * sizeof(float)));
    if (kind == 0)
      dispatch<false, false, 1>(t, groups, 2, 1, x, out, 0, nullptr);
    if (kind == 1)
      dispatch<false, false, 4>(t, groups, 2, 1, x, out, 0, nullptr);
    if (kind == 2)
      dispatch<false, true, 1>(t, prompt, 2, 3, q, out, 0, nullptr);
    if (kind == 3)
      dispatch<false, true, 1, 2>(t, prompt, 2, 2, q, out, 0, nullptr);
    if (kind == 4)
      dispatch<false, false, 4, 1, true>(t, groups, 2, 1, x, out, 0, nullptr);
    const int stride = kind == 2 || kind == 3 ? 2048 : 1024;
    check(cudaMemcpy(y.data(), out, y.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
      for (int r = 0; r < 1024; r += 13) {
        double expected = 0;
        for (int j = 0; j < 2048; ++j) {
          float scale;
          int value = decode(w.data() + (r / 16 * 16 + j / 128) * tile, t,
                             r % 16, j % 128, defaults, scale);
          expected += double(value) *
                      static_cast<signed char>(
                          decode_x[(order[i] * 64 + j / 32) * 36 + 4 + j % 32]);
        }
        expected *= (1 << (order[i] % 4));
        if (!std::isfinite(y[stride * i + r]))
          throw std::runtime_error("non-finite gate");
        error = std::max(error, std::fabs(expected - y[stride * i + r]));
      }
  }
  check(cudaFree(out));
  check(cudaFree(start));
  check(cudaFree(count));
  check(cudaFree(tok));
  check(cudaFree(x));
  check(cudaFree(q));
  return error;
}

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
    return 77;
  // Cold staging must not invalidate capture or put a host copy in the graph.
  cudaStream_t stream;
  cudaGraph_t graph;
  int *marker = nullptr;
  check(cudaMalloc(&marker, sizeof(int)));
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  prepare();
  check(cudaMemsetAsync(marker, 0, sizeof(int), stream));
  check(cudaStreamEndCapture(stream, &graph));
  size_t nodes = 0;
  check(cudaGraphGetNodes(graph, nullptr, &nodes));
  if (nodes != 1) return 3;
  check(cudaGraphDestroy(graph));
  check(cudaStreamDestroy(stream));
  check(cudaFree(marker));
  std::mt19937 rng(42);
  double error = 0;
  for (int t : {160, 161}) {
    int tile = bytes(t) * 16;
    std::vector<Byte> w(tile * 1024);
    for (auto &c : w)
      c = Byte(rng());
    for (int j = 0; j < 1024; j++)
      for (int i = 0; i < 16; i++) {
        uint16_t s = rng() % 2 ? 0x3c00 : 0xbc00;
        std::memcpy(&w[(j + 1) * tile - 32 + 2 * i], &s, 2);
      }
    auto dw = device(w);
    auto ptr = device(std::vector<unsigned long long>{
        reinterpret_cast<unsigned long long>(dw), 0});
    for (int n : {1, 2, 8, 9, 12, 15, 16, 17, 31, 32, 33, 49}) {
      error = std::max(error, gate(t, n, rng, tile, w, dw, ptr));
      std::vector<Q8Blk> x(n * 8);
      for (auto &block : x) {
        for (auto &q : block.q)
          q = {U(rng()), U(rng())};
        block.d = float(1 << (((&block - x.data()) / 8) % 4));
      }
      std::vector<int> dst(n);
      for (int i = 0; i < n; i++)
        dst[i] = n - i - 1;
      std::vector<float> y(n * 2048);
      auto dx = device(x);
      auto dy = device(y);
      auto start = device(std::vector<int>{0, n, n}),
           count = device(std::vector<int>{2}), out = device(dst);
      Groups g{ptr, start, count, out, nullptr};
      Prompt prompt{};
      prompt.ptr[0] = dw;
      prompt.start = start;
      prompt.count = 2;
      for (int kind = 0; kind < 4; ++kind) {
        check(cudaMemset(dy, 0xff, y.size() * sizeof(float)));
        if (kind == 1)
          dispatch<true, true, 1>(t, prompt, 2, 3, dx, dy, 0, nullptr);
        else if (kind == 2)
          dispatch<true, true, 1, 2>(t, prompt, 2, 2, dx, dy, 0, nullptr);
        else if (kind == 3)
          dispatch<true, false, 1, 1, true>(t, g, 2, 1, dx, dy, 0, nullptr);
        else
          dispatch<true, false, 1>(t, g, 2, 1, dx, dy, 0, nullptr);
        check(cudaMemcpy(y.data(), dy, y.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        for (int r = 0; r < 2048; r++)
          for (int i = 0; i < n; i++) {
            double expected = 0;
            for (int j = 0; j < 512; j++) {
              float scale;
              int level = decode(w.data() + (r / 16 * 4 + j / 128) * tile, t,
                                 r % 16, j % 128, defaults, scale);
              expected += double(level) * reinterpret_cast<const signed char *>(
                                              x[i * 8 + j / 64].q)[j % 64];
            }
            expected *= (1 << (i % 4));
            float value = y[(kind == 1 || kind == 2 ? i : dst[i]) * 2048 + r];
            if (!std::isfinite(value))
              return 2;
            error = std::max(error, std::fabs(value - expected));
          }
      }
      check(cudaFree(start));
      check(cudaFree(count));
      check(cudaFree(out));
      check(cudaFree(dx));
      check(cudaFree(dy));
    }
    check(cudaFree(ptr));
    check(cudaFree(dw));
  }
  std::printf("int_max_diff=%.0f\n", error);
  return error != 0;
}
