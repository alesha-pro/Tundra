// SPDX-License-Identifier: MIT
#include "strata/artifact/gguf_reader.hpp"
#include "qwen4_adapter.hpp"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cstring>

// Exercise the runner's binding step without a native engine or process flags.
#define TUNDRA_FROST_RUNNER
#define TUNDRA_FROST_BIND_ONLY
#include "../../src/q4lite/q4_modular_entry.cpp"
#undef TUNDRA_FROST_BIND_ONLY
#undef TUNDRA_FROST_RUNNER

namespace {
namespace fs = std::filesystem;

// A sparse file supplies the full declared payload without materializing it.
void fixture(const fs::path &path, int8_t first, uint32_t alignment,
             int shard = -1, const char *arch = "qwen4exp") {
  using strata::MetaType;
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  const auto put = [&](auto v) {
    out.write(reinterpret_cast<const char *>(&v), sizeof(v));
  };
  const auto text = [&](const std::string &v) {
    put(uint64_t(v.size()));
    out.write(v.data(), v.size());
  };
  put(uint32_t(0x46554747));
  put(uint32_t(3));
  put(uint64_t(shard == 0 ? 0 : 1));
  put(uint64_t(shard < 0 ? 4 : shard == 0 ? 6 : 2));
  if (shard >= 0) {
    text("split.no");
    put(MetaType::U16);
    put(uint16_t(shard));
    text("split.count");
    put(MetaType::U16);
    put(uint16_t(2));
  }
  if (shard <= 0) {
    text("general.architecture");
    put(MetaType::STRING);
    text(arch);
    text("general.alignment");
    put(MetaType::U32);
    put(alignment);
    text("tundra.frost.version");
    put(MetaType::U32);
    put(uint32_t(1));
    text("tundra.frost.codebook3");
    put(MetaType::ARRAY);
    put(MetaType::I8);
    auto levels = tundra::frost::defaults.three;
    levels[0] = first;
    put(uint64_t(levels.size()));
    out.write(reinterpret_cast<const char *>(levels.data()), levels.size());
    if (shard == 0) return;
  }
  text("blk.0.ffn_gate_exps.weight");
  put(uint32_t(3));
  for (uint64_t d : {2048, 512, 256}) put(d);
  put(uint32_t(160));
  put(uint64_t(0));
  const auto pos = uint64_t(out.tellp());
  const auto start = (pos + alignment - 1) / alignment * alignment;
  if (alignment == 1 && start % 16 == 0)
    throw std::runtime_error("fixture must have unaligned payload");
  out.seekp(start + 2097152ull * 60 - 1);
  out.put(0);
  out.close();
}

bool probe_profiles() {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = fs::temp_directory_path() / ("frost-" + std::to_string(stamp));
  if (!fs::create_directory(dir)) return false;
  struct Cleanup {
    fs::path root;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(root, ec);
    }
  } cleanup{dir};
  const auto a = (dir / "a.gguf").string(), b = (dir / "b.gguf").string();
  const auto bad = (dir / "bad.gguf").string();
  fixture(a, -70, 32);
  fixture(b, -71, 32);
  fixture(bad, -70, 1);
  tundra::adapters::Qwen4Adapter adapter;
  if (!adapter.probe_gguf("", a) || !adapter.probe_gguf("", b) ||
      adapter.probe_gguf("", bad))
    return false;
  const strata::GgufFile one(a), two(b);
  if (!one.frost_books() || !two.frost_books() ||
      one.frost_books()->three[0] != -70 || two.frost_books()->three[0] != -71)
    return false;
  const auto maya = (dir / "Hy4.1-Flash-Maya-S-IQ2_S-00001-of-00002.gguf").string();
  fixture(maya, -70, 32, 0, "hy_v4_flash");
  bind_frost_books({"--native", maya, "--hy41-direct", "--help"});
  bind_frost_books({"--native", maya, "--help"});
  bind_frost_books({"--native", (dir / "missing.gguf").string()});

  const auto head = (dir / "model-00001-of-00002.gguf").string();
  const auto tail = (dir / "model-00002-of-00002.gguf").string();
  fixture(head, -128, 32, 0);
  fixture(tail, 0, 32, 1);
  // A direct launch bypasses even a complete split. After -- the same
  // word is data and the invalid codebook level must still be rejected.
  bind_frost_books({"--native", head, "--hy41-direct"});
  try {
    bind_frost_books({"--native", head, "--", "--hy41-direct"});
    return false;
  } catch (const std::runtime_error &e) {
    if (std::string_view(e.what()) != "FROST: invalid level in tundra.frost.codebook3")
      return false;
  }
  fixture(head, -71, 32, 0);
  const strata::GgufModel split({head, tail});
  if (!split.meta().frost_books() || split.meta().frost_books()->three[0] != -71 ||
      !split.find("blk.0.ffn_gate_exps.weight"))
    return false;
  // Resolve the metadata from the continuation, then bind a matching
  // single-file model. A different profile may be probed but cannot bind.
  bind_frost_books({"--native", tail});
  if (tundra::frost::books().three[0] != -71) return false;
  bind_frost_books({"--native", b});
  try {
    bind_frost_books({"--native", a});
    return false;
  } catch (const std::runtime_error &e) {
    if (std::string_view(e.what()) != "FROST: conflicting books in one runner")
      return false;
  }
  return adapter.probe_gguf("", a) && tundra::frost::books().three[0] == -71;
}
} // namespace

int main() {
  using namespace tundra::frost;
  for (int type : {160, 161}) {
    int n = 0, b = 0;
    if (!strata::block_geometry(type, n, b) || n != 128 ||
        b != (type == 160 ? 60 : 74))
      return 1;
    std::array<uint8_t, 1184> tile{};
    const int bank = type == 160 ? 32 : 16;
    for (int i = 0; i < 16; i++) {
      uint16_t s = i % 2 ? 0xbc00 : 0x4000;
      std::memcpy(tile.data() + 16 * b - 32 + 4 * (i % 8) + 2 * (i / 8), &s, 2);
    }
    for (int r = 0; r < 16; r++)
      for (int c = 0; c < 128; c++) {
        float scale = 0;
        int v = decode(tile.data(), type, r, c, defaults, scale);
        int ix = r % 2 ? 8 * bank : 0;
        if (scale != (r % 2 ? 1.f : 2.f) ||
            v != (type == 160 ? defaults.three[ix] : defaults.four[ix]))
          return 2;
      }
    std::memset(tile.data(), 255, 16 * b - 32);
    for (int r = 0; r < 16; r++)
      for (int c = 0; c < 128; c++) {
        float scale = 0;
        int v = decode(tile.data(), type, r, c, defaults, scale);
        int ix = 8 * bank * (1 + r % 2) - 1;
        if (v != (type == 160 ? defaults.three[ix] : -defaults.four[ix]))
          return 3;
      }
  }
  if (!pair(160, 161, 2048, 512) || pair(160, 23, 2048, 512) ||
      pair(161, 161, 2560, 640))
    return 4;
  if (routed_lora_supported(FROST3, FROST3) ||
      routed_lora_supported(FROST4, FROST4) ||
      routed_lora_supported(FROST3, FROST4) ||
      routed_lora_supported(FROST3, 23) ||
      routed_lora_supported(23, FROST4) ||
      !routed_lora_supported(23, 23) ||
      !routed_lora_supported(12, 14))
    return 6;
  if (!probe_profiles()) return 5;
  std::puts("FROST host checks passed: geometry, alignment, profile isolation and entry binding");
}
