// SPDX-License-Identifier: MIT
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/frost.hpp"
#include "strata/quant/frost_dense_ref.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace tundra::frost;
using namespace tundra::frost::ref;

void require(bool ok, const std::string &msg) {
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

// Write a minimal sparse GGUF v3 fixture for testing 2D dense FROST validation.
struct DenseGgufSpec {
  std::string arch = "muse-glimmer";
  uint32_t alignment = 32;
  bool write_version = true;
  uint32_t version = 1;
  bool write_profile = true;
  std::string profile = "frost3.5";
  bool write_method = true;
  std::string method = "full_k_cd_gptaq";
  bool write_cb3 = true;
  int8_t cb3_override = 0;
  bool override_cb3_val = false;
  bool write_cb4 = true;
  int8_t cb4_override = 0;
  bool override_cb4_val = false;
  struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
    uint64_t extra_offset = 0;
  };
  std::vector<TensorSpec> tensors;
  bool truncate_tail = false;
};

void write_dense_fixture(const fs::path &path, const DenseGgufSpec &spec) {
  using strata::MetaType;
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  const auto put = [&](auto v) {
    out.write(reinterpret_cast<const char *>(&v), sizeof(v));
  };
  const auto text = [&](const std::string &v) {
    put(uint64_t(v.size()));
    out.write(v.data(), static_cast<std::streamsize>(v.size()));
  };

  uint64_t n_kv = 2; // arch + alignment
  if (spec.write_version) ++n_kv;
  if (spec.write_profile) ++n_kv;
  if (spec.write_method) ++n_kv;
  if (spec.write_cb3) ++n_kv;
  if (spec.write_cb4) ++n_kv;

  put(uint32_t(0x46554747u));
  put(uint32_t(3u));
  put(uint64_t(spec.tensors.size()));
  put(n_kv);

  text("general.architecture");
  put(MetaType::STRING);
  text(spec.arch);

  text("general.alignment");
  put(MetaType::U32);
  put(spec.alignment);

  if (spec.write_version) {
    text("tundra.frost.version");
    put(MetaType::U32);
    put(spec.version);
  }
  if (spec.write_profile) {
    text("tundra.frost.profile");
    put(MetaType::STRING);
    text(spec.profile);
  }
  if (spec.write_method) {
    text("tundra.frost.method");
    put(MetaType::STRING);
    text(spec.method);
  }
  if (spec.write_cb3) {
    text("tundra.frost.codebook3");
    put(MetaType::ARRAY);
    put(MetaType::I8);
    auto cb3 = defaults_zero.three;
    if (spec.override_cb3_val) cb3[0] = spec.cb3_override;
    put(uint64_t(cb3.size()));
    out.write(reinterpret_cast<const char *>(cb3.data()),
              static_cast<std::streamsize>(cb3.size()));
  }
  if (spec.write_cb4) {
    text("tundra.frost.codebook4");
    put(MetaType::ARRAY);
    put(MetaType::I8);
    auto cb4 = defaults.four;
    if (spec.override_cb4_val) cb4[0] = spec.cb4_override;
    put(uint64_t(cb4.size()));
    out.write(reinterpret_cast<const char *>(cb4.data()),
              static_cast<std::streamsize>(cb4.size()));
  }

  uint64_t cur_off = 0;
  for (const auto &t : spec.tensors) {
    text(t.name);
    put(uint32_t(t.shape.size()));
    for (uint64_t d : t.shape) put(d);
    put(t.type);
    const uint64_t off = cur_off + t.extra_offset;
    put(off);
    uint64_t sz = 0;
    if (known(static_cast<int>(t.type)) && t.shape.size() >= 2) {
      sz = dense_bytes(static_cast<int>(t.type),
                       static_cast<int64_t>(t.shape[1]),
                       static_cast<int64_t>(t.shape[0]));
    }
    if (sz == 0) sz = 1024;
    cur_off = off + sz;
    if (spec.alignment > 1) {
      cur_off = (cur_off + spec.alignment - 1) / spec.alignment * spec.alignment;
    }
  }
  const uint64_t pos = static_cast<uint64_t>(out.tellp());
  const uint64_t start =
      spec.alignment > 1
          ? (pos + spec.alignment - 1) / spec.alignment * spec.alignment
          : pos;
  const uint64_t total_payload =
      spec.truncate_tail && cur_off > 64 ? cur_off - 64 : cur_off;
  if (start + total_payload > pos) {
    out.seekp(static_cast<std::streamoff>(start + total_payload - 1));
    out.put(0);
  }
  out.close();
}

void test_pack_decode_boundaries() {
  std::mt19937 rng(1337);
  const std::array<int, 8> boundary_cols = {0, 7, 8, 15, 31, 32, 63, 64};
  for (int type : {FROST3, FROST4}) {
    const Books &book_a = (type == FROST3) ? defaults : defaults;
    const Books &book_b = (type == FROST3) ? defaults_zero : defaults;
    for (const Books *bp : {&book_a, &book_b}) {
      const Books &b = *bp;
      std::array<uint8_t, 16 * 128> codes{};
      std::array<uint8_t, 16 * 16> tids{};
      std::array<uint16_t, 16> scales{};
      const int max_code = (type == FROST3) ? 8 : 16;
      const int max_tid = (type == FROST3) ? 32 : 16;

      // Alternate bank 0 (positive sign bit = 0) and bank 1 (sign bit = 1)
      // with distinct FP16 magnitudes across all 16 rows.
      for (int r = 0; r < 16; ++r) {
        const float mag = 0.25f * static_cast<float>(r + 1);
        const bool bank1 = (r % 2) != 0;
        scales[r] = fp32_to_fp16(bank1 ? -mag : mag);
      }
      for (int r = 0; r < 16; ++r) {
        for (int g = 0; g < 16; ++g) {
          tids[r * 16 + g] = static_cast<uint8_t>((r * 5 + g * 3 + (rng() % max_tid)) % max_tid);
        }
        for (int c = 0; c < 128; ++c) {
          codes[r * 128 + c] = static_cast<uint8_t>(rng() % max_code);
        }
        // Force extreme codes (0, max_code-1, negative bit for FROST4) at all boundaries.
        for (int bc : boundary_cols) {
          codes[r * 128 + bc] = static_cast<uint8_t>((r + bc) % 2 ? (max_code - 1) : 0);
        }
        codes[r * 128 + 127] = static_cast<uint8_t>(max_code - 1);
        if (type == FROST4) {
          codes[r * 128 + 7] = 8;   // negative min magnitude
          codes[r * 128 + 8] = 15;  // negative max magnitude
          codes[r * 128 + 63] = 0;  // positive min magnitude
          codes[r * 128 + 64] = 7;  // positive max magnitude
          codes[r * 128 + 127] = 15;
        }
      }

      std::vector<uint8_t> tile(static_cast<size_t>(tile_bytes(type)));
      pack_tile(type, codes.data(), tids.data(), scales.data(), tile.data());

      std::array<int, 16 * 128> levels{};
      std::array<float, 16> dec_scales{};
      decode_tile_levels(tile.data(), type, b, levels.data(), dec_scales.data());

      for (int r = 0; r < 16; ++r) {
        const float expected_scale =
            strata::quant::fp16_to_fp32(scales[r] & 0x7FFFu);
        require(dec_scales[r] == expected_scale, "scale mismatch at row " + std::to_string(r));
        const int bank_off = ((scales[r] >> 15) & 1u) * max_tid;
        for (int c = 0; c < 128; ++c) {
          const int tid = tids[r * 16 + (c / 8)];
          const int code = codes[r * 128 + c];
          const int idx = 8 * (tid + bank_off) + (code & 7);
          const int expected_lv =
              (type == FROST3) ? b.three[idx]
                               : ((code & 8) ? -b.four[idx] : b.four[idx]);
          require(levels[r * 128 + c] == expected_lv,
                  "level mismatch type=" + std::to_string(type) + " r=" +
                      std::to_string(r) + " c=" + std::to_string(c));
        }
      }
    }
  }
}

void test_unequal_scales_dot_a32_and_a64() {
  std::mt19937 rng(2027);
  constexpr int K = 256; // 2 K128 tiles, 4 K64 halves, 8 K32 sub-blocks
  for (int type : {FROST3, FROST4}) {
    const int tb = tile_bytes(type);
    std::vector<uint8_t> row_group(static_cast<size_t>(2 * tb));
    std::array<std::array<int, 16 * 128>, 2> exp_lv{};
    std::array<std::array<float, 16>, 2> exp_sc{};
    const int max_code = (type == FROST3) ? 8 : 16;
    const int max_tid = (type == FROST3) ? 32 : 16;

    for (int kt = 0; kt < 2; ++kt) {
      std::array<uint8_t, 16 * 128> codes{};
      std::array<uint8_t, 16 * 16> tids{};
      std::array<uint16_t, 16> scales{};
      for (int r = 0; r < 16; ++r) {
        // Distinct K128 scale between kt=0 and kt=1, alternating banks.
        const float mag = float(1 << ((r + kt * 2) % 4));
        scales[r] = fp32_to_fp16(((r + kt) % 2) ? -mag : mag);
        for (int g = 0; g < 16; ++g) tids[r * 16 + g] = static_cast<uint8_t>(rng() % max_tid);
        for (int c = 0; c < 128; ++c) codes[r * 128 + c] = static_cast<uint8_t>(rng() % max_code);
      }
      pack_tile(type, codes.data(), tids.data(), scales.data(),
                row_group.data() + static_cast<size_t>(kt * tb));
      decode_tile_levels(row_group.data() + static_cast<size_t>(kt * tb), type,
                         defaults_zero, exp_lv[kt].data(), exp_sc[kt].data());
    }

    std::array<int8_t, K> q_act{};
    for (int i = 0; i < K; ++i) q_act[i] = static_cast<int8_t>(int(rng() % 63) - 31);
    const std::array<float, 8> d_k32 = {1.f, 2.f, 4.f, 8.f, 0.5f, 1.5f, 3.f, 0.25f};
    const std::array<float, 4> d_k64 = {1.f, 4.f, 0.5f, 2.f};

    for (int r = 0; r < 16; ++r) {
      double naive_a32 = 0.0;
      double naive_a64 = 0.0;
      for (int c = 0; c < K; ++c) {
        const int kt = c / 128;
        const double w = static_cast<double>(exp_lv[kt][r * 128 + (c % 128)]) *
                         static_cast<double>(exp_sc[kt][r]);
        naive_a32 += w * static_cast<double>(q_act[c]) * static_cast<double>(d_k32[c / 32]);
        naive_a64 += w * static_cast<double>(q_act[c]) * static_cast<double>(d_k64[c / 64]);
      }
      const double got_a32 =
          dot_row_a32(row_group.data(), type, r, K, defaults_zero, q_act.data(), d_k32.data());
      const double got_a64 =
          dot_row_a64(row_group.data(), type, r, K, defaults_zero, q_act.data(), d_k64.data());
      require(std::fabs(naive_a32 - got_a32) == 0.0, "exact a32 dot mismatch");
      require(std::fabs(naive_a64 - got_a64) == 0.0, "exact a64 dot mismatch");
    }
  }
}

void test_geometry_tp_sharding_and_lora_guard() {
  constexpr int64_t D = 6656;
  constexpr int64_t FF = 19968;
  require(dense_ffn_pair(FROST3, FROST3, FROST3, D, FF), "FROST3 full dense");
  require(dense_ffn_pair(FROST3, FROST3, FROST4, D, FF), "FROST3.5 full dense");
  require(dense_ffn_pair(FROST4, FROST4, FROST4, D, FF), "FROST4 full dense");
  require(dense_ffn_pair(FROST3, FROST3, FROST4, D, FF / 2), "TP2 shard 9984");
  require(dense_ffn_pair(FROST3, FROST3, FROST4, D, FF / 3), "TP3 shard 6656");
  require(dense_ffn_pair(FROST3, FROST3, FROST4, D, FF / 4), "TP4 shard 4992");
  require(dense_shape(FROST4, 2304, FF) && dense_shape(FROST4, 2176, FF),
          "TP3 gathered o_down_shard");
  require(!dense_shape(FROST3, 19968, 6656 + 64), "reject K not % 128");
  require(!dense_shape(FROST3, 6656 + 8, 19968), "reject N not % 16");
  require(!dense_shape(12, FF, D), "reject non-FROST type");

  // Qwen4 pair() stays strictly locked to 2048x512.
  require(pair(FROST3, FROST4, 2048, 512) && !pair(FROST4, FROST4, 2560, 640),
          "Qwen4 pair invariant unchanged");

  // ISS #94 LoRA rejection for any FROST FFN weight.
  require(!dense_lora_supported(FROST3, FROST3, FROST3), "block LoRA on FROST3");
  require(!dense_lora_supported(FROST3, FROST3, FROST4), "block LoRA on FROST3.5");
  require(!dense_lora_supported(FROST4, FROST4, FROST4), "block LoRA on FROST4");
  require(!dense_lora_supported(12, 12, FROST4), "block LoRA on partial FROST");
  require(dense_lora_supported(12, 12, 18), "allow LoRA on non-FROST GGUF");

  // Verify exact byte parity for TP2/TP4 slicing on a synthetic [32, 256] matrix.
  constexpr int N = 32, K = 256;
  std::mt19937 rng(777);
  for (int type : {FROST3, FROST4}) {
    const size_t full_bytes = static_cast<size_t>(dense_bytes(type, N, K));
    std::vector<uint8_t> mat(full_bytes);
    for (auto &b : mat) b = static_cast<uint8_t>(rng());
    auto shard_n = slice_dense_matrix(mat.data(), type, N, K, 16, 16, 0, K);
    auto shard_k = slice_dense_matrix(mat.data(), type, N, K, 0, N, 128, 128);
    const size_t tb = static_cast<size_t>(tile_bytes(type));
    require(shard_n.size() == 2 * tb, "N-shard byte size");
    require(shard_k.size() == 2 * tb, "K-shard byte size");
    require(std::memcmp(shard_n.data(), mat.data() + 2 * tb, 2 * tb) == 0,
            "N-shard zero-copy contiguous parity");
    require(std::memcmp(shard_k.data(), mat.data() + 1 * tb, tb) == 0 &&
                std::memcmp(shard_k.data() + tb, mat.data() + 3 * tb, tb) == 0,
            "K-shard 2D tile parity");
  }
}

void test_gguf_dense_validation() {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path dir = fs::temp_directory_path() / ("frost-glimmer-" + std::to_string(stamp));
  require(fs::create_directory(dir), "create temp dir");
  struct Cleanup {
    fs::path root;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(root, ec);
    }
  } cleanup{dir};

  auto expect_throw = [](auto fn, const std::string &substr, const std::string &label) {
    bool threw = false;
    try {
      fn();
    } catch (const std::runtime_error &e) {
      threw = true;
      if (!substr.empty() && std::string(e.what()).find(substr) == std::string::npos) {
        throw std::runtime_error("FAIL (" + label + "): unexpected error: " + e.what());
      }
    }
    require(threw, "expected throw for " + label);
  };

  // 1) Valid 2D dense Glimmer FROST3.5 GGUF (gate=160, up=160, down=161)
  {
    DenseGgufSpec ok;
    ok.tensors = {
        {"blk.0.ffn_gate.weight", {6656, 19968}, FROST3, 0},
        {"blk.0.ffn_up.weight", {6656, 19968}, FROST3, 0},
        {"blk.0.ffn_down.weight", {19968, 6656}, FROST4, 0},
    };
    const fs::path p = dir / "valid_dense.gguf";
    write_dense_fixture(p, ok);
    const strata::GgufFile g(p.string());
    require(g.frost_books() != nullptr, "valid dense GGUF exposes frost_books");
    require(g.frost_books()->three == defaults_zero.three, "valid dense GGUF preserves ZERO codebook3");
    require(g.find("blk.0.ffn_gate.weight") != nullptr, "gate found");
    require(g.find("blk.0.ffn_down.weight") != nullptr, "down found");
  }

  // 2) Valid 4D-padded trailing unit axes [6656, 19968, 1, 1]
  {
    DenseGgufSpec padded;
    padded.tensors = {{"blk.0.ffn_gate.weight", {6656, 19968, 1, 1}, FROST3, 0}};
    const fs::path p = dir / "padded_dense.gguf";
    write_dense_fixture(p, padded);
    const strata::GgufFile g(p.string());
    require(g.frost_books() != nullptr, "trailing unit axes accepted");
  }

  // 3) Reject unaligned payload offset (extra_offset = 8)
  {
    DenseGgufSpec bad;
    bad.tensors = {{"blk.0.ffn_gate.weight", {6656, 19968}, FROST3, 8}};
    const fs::path p = dir / "bad_align.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "invalid dense tensor", "bad alignment");
  }

  // 4) Reject non-FFN tensor typed as FROST
  {
    DenseGgufSpec bad;
    bad.tensors = {{"blk.0.attn_q.weight", {6656, 4096}, FROST3, 0}};
    const fs::path p = dir / "bad_role.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "invalid dense tensor", "non-FFN FROST");
  }

  // 5) Reject bad K divisibility (K not % 128)
  {
    DenseGgufSpec bad;
    bad.tensors = {{"blk.0.ffn_gate.weight", {6656 + 64, 19968}, FROST3, 0}};
    const fs::path p = dir / "bad_k.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "invalid dense tensor", "bad K");
  }

  // 6) Reject truncated payload
  {
    DenseGgufSpec bad;
    bad.tensors = {{"blk.0.ffn_gate.weight", {128, 16}, FROST3, 0}};
    bad.truncate_tail = true;
    const fs::path p = dir / "truncated.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "invalid dense tensor", "truncated payload");
  }

  // 7) Reject unsupported version, unsupported profile, invalid codebook levels
  {
    DenseGgufSpec bad;
    bad.version = 2;
    bad.tensors = {{"blk.0.ffn_gate.weight", {128, 16}, FROST3, 0}};
    const fs::path p = dir / "bad_ver.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "unsupported container version", "bad version");
  }
  {
    DenseGgufSpec bad;
    bad.profile = "frost9";
    bad.tensors = {{"blk.0.ffn_gate.weight", {128, 16}, FROST3, 0}};
    const fs::path p = dir / "bad_prof.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "unsupported profile", "bad profile");
  }
  {
    DenseGgufSpec bad;
    bad.override_cb3_val = true;
    bad.cb3_override = -128;
    bad.tensors = {{"blk.0.ffn_gate.weight", {128, 16}, FROST3, 0}};
    const fs::path p = dir / "bad_cb3.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "invalid level in tundra.frost.codebook3", "bad cb3");
  }
  {
    DenseGgufSpec bad;
    bad.override_cb4_val = true;
    bad.cb4_override = -1;
    bad.tensors = {{"blk.0.ffn_down.weight", {128, 16}, FROST4, 0}};
    const fs::path p = dir / "bad_cb4.gguf";
    write_dense_fixture(p, bad);
    expect_throw([&] { strata::GgufFile g(p.string()); }, "invalid level in tundra.frost.codebook4", "bad cb4");
  }
}

} // namespace

int main() {
  try {
    test_pack_decode_boundaries();
    test_unequal_scales_dot_a32_and_a64();
    test_geometry_tp_sharding_and_lora_guard();
    test_gguf_dense_validation();
    std::puts("FROST dense Glimmer host checks passed: pack/decode boundaries, a32/a64 dot, TP1-TP4 shards, GGUF container and LoRA guard");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
