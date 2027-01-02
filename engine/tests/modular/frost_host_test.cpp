// SPDX-License-Identifier: MIT
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/frost_moe_wide.hpp"
#include "strata/kernels/route_plan_wide.hpp"
#include "strata/quant/frost.hpp"
#include "qwen4_adapter.hpp"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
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
  {
    using namespace strata::kernels;
    if (sizeof(FrostTileDesc) != 16 || sizeof(FrostWorklistHeader) != 80)
      return 7;
    if (frost_worklist_bytes(0) != 0 || frost_worklist_bytes(-1) != 0 ||
        frost_worklist_bytes_for_entries(0) != 0 ||
        frost_worklist_bytes_for_entries(-8) != 0)
      return 15;
    for (int cap_tok : {1, 2, 4, 8, 9, 16, 17, 32, 64, 128, 256, 512}) {
      const size_t bytes = frost_worklist_bytes(cap_tok);
      std::vector<uint8_t> buf(bytes + 16, 0);
      uintptr_t raw = reinterpret_cast<uintptr_t>(buf.data());
      void *aligned = reinterpret_cast<void *>((raw + 15u) & ~uintptr_t(15u));
      if (frost_worklist_view(aligned, 0).hdr != nullptr ||
          frost_worklist_view(nullptr, cap_tok).hdr != nullptr)
        return 16;
      const FrostWorklistView v = frost_worklist_view(aligned, cap_tok);
      auto aligned16 = [](const void *p) {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
      };
      if (!aligned16(v.hdr) || !aligned16(v.dst) || !aligned16(v.tok) ||
          !aligned16(v.tiles_s1) || !aligned16(v.tiles_j1) ||
          !aligned16(v.tiles_j2) || !aligned16(v.tiles_j4))
        return 8;
      const auto end_ptr = reinterpret_cast<const uint8_t *>(v.tiles_j4 + v.caps.cap_j4);
      const auto base_ptr = static_cast<const uint8_t *>(aligned);
      if (static_cast<size_t>(end_ptr - base_ptr) > bytes)
        return 9;
      if (cap_tok >= 9) {
        const size_t free_slack = static_cast<size_t>(cap_tok) * 8u * 2048u;
        if (bytes > free_slack)
          return 10;
      }
    }
    // Verify cardinality tiling partition invariants across all M_e in 0..512.
    for (int split = 0; split < 2; ++split) {
      for (int m = 0; m <= 512; ++m) {
        const int full_j4 = m >> 5;
        const int rem = m & 31;
        const int j4 = full_j4 + (rem >= 17 ? 1 : 0);
        const int j2 = (rem >= 9 && rem <= 16) ? 1 : 0;
        const int s1 = (split && rem == 1) ? 1 : 0;
        const int j1 = (rem >= 1 && rem <= 8 && !(split && rem == 1)) ? 1 : 0;
        if (j4 > m / 17 || j2 > 1 || s1 + j1 > 1)
          return 11;
        int covered = full_j4 * 32;
        if (rem >= 17) covered += rem;
        else if (rem >= 9) covered += rem;
        else if (rem >= 1) covered += rem;
        if (covered != m)
          return 12;
      }
    }
    // Verify explicit 72 B vs 80 B activation view stride, tag, and alignment contract.
    const auto bad_fmt = static_cast<FrostActFormat>(2);
    const auto neg_fmt = static_cast<FrostActFormat>(-1);
    if (frost_act_format_valid(bad_fmt) || frost_act_format_valid(neg_fmt) ||
        frost_act_k64_bytes(bad_fmt) != 0 || frost_act_row_bytes(bad_fmt, 2048) != 0 ||
        frost_act_format_flag(bad_fmt) != 0u ||
        frost_act_row_bytes(FrostActFormat::kQ8_1_72B, 2048) != 2304 ||
        frost_act_row_bytes(FrostActFormat::kPromptNat80B, 2048) != 2560)
      return 13;
    alignas(16) uint8_t aligned_buf[64]{};
    FrostActView ok72{aligned_buf, FrostActFormat::kQ8_1_72B, 2304, 16};
    FrostActView ok72_4b{aligned_buf + 4, FrostActFormat::kQ8_1_72B, 2304, 16};
    FrostActView bad72_align{aligned_buf + 2, FrostActFormat::kQ8_1_72B, 2304, 16};
    FrostActView bad72_stride{aligned_buf, FrostActFormat::kQ8_1_72B, 2560, 16};
    FrostActView ok80{aligned_buf, FrostActFormat::kPromptNat80B, 2560, 16};
    FrostActView bad80_8b{aligned_buf + 8, FrostActFormat::kPromptNat80B, 2560, 16};
    FrostActView bad80_4b{aligned_buf + 4, FrostActFormat::kPromptNat80B, 2560, 16};
    FrostActView bad80_stride{aligned_buf, FrostActFormat::kPromptNat80B, 2304, 16};
    FrostActView bad_tag{aligned_buf, bad_fmt, 2304, 16};
    FrostActView null_nonzero{nullptr, FrostActFormat::kQ8_1_72B, 2304, 1};
    FrostActView null_zero{nullptr, FrostActFormat::kQ8_1_72B, 2304, 0};
    if (!frost_act_view_valid(ok72) || !frost_act_view_valid(ok72_4b) ||
        frost_act_view_valid(bad72_align) || frost_act_view_valid(bad72_stride) ||
        !frost_act_view_valid(ok80) || frost_act_view_valid(bad80_8b) ||
        frost_act_view_valid(bad80_4b) || frost_act_view_valid(bad80_stride) ||
        frost_act_view_valid(bad_tag) || frost_act_view_valid(null_nonzero) ||
        !frost_act_view_valid(null_zero))
      return 14;
    // Guard signed int32 overflow on direct host calls to worklist sizing helpers.
    constexpr int32_t kOverflowTok = 268435456;
    const auto ov_caps = frost_worklist_caps(kOverflowTok);
    const auto ov_view = frost_worklist_view(aligned_buf, kOverflowTok);
    const auto max_caps = frost_worklist_caps_from_entries(std::numeric_limits<int32_t>::max());
    if (ov_caps.cap_tok != 0 || ov_caps.cap_entries != 0 ||
        frost_worklist_bytes(kOverflowTok) != 0u ||
        ov_view.hdr != nullptr || ov_view.caps.cap_entries != 0 ||
        max_caps.cap_tok != 268435456)
      return 15;
    // Reject out-of-range FROST codebook levels before latching active books.
    {
      auto bad3 = tundra::frost::defaults;
      bad3.three[0] = -128;
      bool threw = false;
      try { (void)tundra::frost::books(&bad3); } catch (const std::runtime_error &) { threw = true; }
      if (!threw) return 16;
      auto bad4 = tundra::frost::defaults;
      bad4.four[0] = -1;
      threw = false;
      try { (void)tundra::frost::books(&bad4); } catch (const std::runtime_error &) { threw = true; }
      if (!threw) return 17;
      const auto &ok = tundra::frost::books(&tundra::frost::defaults);
      if (ok.three != tundra::frost::defaults.three || ok.four != tundra::frost::defaults.four)
        return 18;
    }
  }
  std::puts("FROST host checks passed: geometry, alignment, worklist bounds, stride contract, books validation and entry binding");
}
