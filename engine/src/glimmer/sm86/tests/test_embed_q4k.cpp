// Host unit tests for Q4_K token_embd lookup, VRAM planner accounting, and --ubatch parsing.

#include "glimmer/kernels/embed_q4k.cuh"
#include "runner/kv_policy.hpp"
#include "glimmer_planner.hpp"
#include "glimmer_protocol.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

uint16_t f32_to_fp16_bits(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    const int exp = static_cast<int>((f >> 23) & 0xFFu) - 127;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = -14 - exp + 13;
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t h_mant = (mant + 0x00001000u) >> 13;
    return static_cast<uint16_t>(sign | (h_exp + h_mant));
}

// Independent scalar reference packing of 8 6-bit (scale, min) pairs into 12 bytes.
void pack_q4k_scales_ref(const int sc[8], const int mn[8], uint8_t out[12]) {
    std::memset(out, 0, 12);
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<uint8_t>((sc[i] & 63) | (((sc[i + 4] >> 4) & 3) << 6));
        out[i + 4] = static_cast<uint8_t>((mn[i] & 63) | (((mn[i + 4] >> 4) & 3) << 6));
        out[i + 8] = static_cast<uint8_t>((sc[i + 4] & 15) | ((mn[i + 4] & 15) << 4));
    }
}

void build_q4k_block(uint8_t blk[144], uint16_t d_bits, uint16_t dmin_bits,
                     const int sc[8], const int mn[8], const uint8_t q_vals[256]) {
    blk[0] = static_cast<uint8_t>(d_bits & 0xFFu);
    blk[1] = static_cast<uint8_t>(d_bits >> 8);
    blk[2] = static_cast<uint8_t>(dmin_bits & 0xFFu);
    blk[3] = static_cast<uint8_t>(dmin_bits >> 8);
    pack_q4k_scales_ref(sc, mn, blk + 4);
    for (int g = 0; g < 4; ++g) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t lo = q_vals[64 * g + l] & 0x0Fu;
            const uint8_t hi = q_vals[64 * g + 32 + l] & 0x0Fu;
            blk[16 + 32 * g + l] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

void test_scale_min_bit_exact() {
    std::mt19937 rng(0xC0FFEE12u);
    uint8_t packed[12];
    for (int iter = 0; iter < 512; ++iter) {
        int sc[8], mn[8];
        for (int s = 0; s < 8; ++s) {
            if (iter == 0) {
                sc[s] = 0;
                mn[s] = 0;
            } else if (iter == 1) {
                sc[s] = 63;
                mn[s] = 63;
            } else if (iter == 2) {
                sc[s] = (s * 9 + 3) & 63;
                mn[s] = (63 - s * 7) & 63;
            } else {
                sc[s] = static_cast<int>(rng() & 63u);
                mn[s] = static_cast<int>(rng() & 63u);
            }
        }
        pack_q4k_scales_ref(sc, mn, packed);
        for (int s = 0; s < 8; ++s) {
            int dec_sc = -1;
            int dec_mn = -1;
            glimmer::decode_q4k_scale_min(packed, s, dec_sc, dec_mn);
            require(dec_sc == sc[s], "scale mismatch at subblock " + std::to_string(s));
            require(dec_mn == mn[s], "min mismatch at subblock " + std::to_string(s));
        }
    }
}

void test_dequant_row_bit_exact() {
    constexpr int H = glimmer::kQ4kEmbedHidden; // 6656 = 26 * 256
    constexpr int n_blocks = glimmer::kQ4kEmbedSuperblocks;
    std::mt19937 rng(20261229u);

    std::vector<uint8_t> row(glimmer::kQ4kEmbedRowBytes, 0);
    std::vector<float> ref(H, 0.0f);

    // Include special FP16 values in the first few blocks: normal, subnormal, negative, zero.
    const uint16_t special_d[4] = {
        f32_to_fp16_bits(0.015625f),
        0x0001u, // smallest positive FP16 subnormal
        f32_to_fp16_bits(-0.03125f),
        0x0000u  // +0.0
    };
    const uint16_t special_m[4] = {
        f32_to_fp16_bits(0.125f),
        0x03FFu, // largest FP16 subnormal
        f32_to_fp16_bits(0.0625f),
        0x8000u  // -0.0
    };

    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t d_bits =
            (b < 4) ? special_d[b] : f32_to_fp16_bits(0.001f * static_cast<float>((rng() % 500) + 1));
        const uint16_t m_bits =
            (b < 4) ? special_m[b] : f32_to_fp16_bits(0.001f * static_cast<float>(rng() % 500));
        int sc[8], mn[8];
        for (int s = 0; s < 8; ++s) {
            sc[s] = static_cast<int>(rng() & 63u);
            mn[s] = static_cast<int>(rng() & 63u);
        }
        uint8_t q_vals[256];
        for (int i = 0; i < 256; ++i) {
            q_vals[i] = static_cast<uint8_t>(rng() & 15u);
        }
        build_q4k_block(row.data() + static_cast<size_t>(b) * 144u, d_bits, m_bits, sc, mn, q_vals);

        const float d = glimmer::fp16_bits_to_f32_host(d_bits);
        const float dmin = glimmer::fp16_bits_to_f32_host(m_bits);
        for (int s = 0; s < 8; ++s) {
            const float a = d * static_cast<float>(sc[s]);
            const float c = dmin * static_cast<float>(mn[s]);
            for (int l = 0; l < 32; ++l) {
                const int idx = b * 256 + s * 32 + l;
                ref[static_cast<size_t>(idx)] = a * static_cast<float>(q_vals[s * 32 + l]) - c;
            }
        }
    }

    std::vector<float> got(H, -999.0f);
    require(glimmer::dequant_q4k_row_f32(row.data(), H, got.data()), "dequant_q4k_row_f32 returned false");
    for (int i = 0; i < H; ++i) {
        uint32_t rb = 0, gb = 0;
        std::memcpy(&rb, &ref[static_cast<size_t>(i)], sizeof(rb));
        std::memcpy(&gb, &got[static_cast<size_t>(i)], sizeof(gb));
        require(rb == gb, "bit-exact mismatch at index " + std::to_string(i));
    }

    // Invalid argument checks (no UB under ASan/UBSan).
    require(!glimmer::dequant_q4k_row_f32(nullptr, H, got.data()), "null src must fail");
    require(!glimmer::dequant_q4k_row_f32(row.data(), H, nullptr), "null dst must fail");
    require(!glimmer::dequant_q4k_row_f32(row.data(), 100, got.data()), "non-256 multiple must fail");
}

void test_host_lookup_raw_rmsnorm_and_negative_ids() {
    constexpr int H = glimmer::kQ4kEmbedHidden;
    constexpr int V = 16;
    std::mt19937 rng(42u);
    std::vector<uint8_t> table(static_cast<size_t>(V) * glimmer::kQ4kEmbedRowBytes, 0);
    std::vector<std::vector<float>> ref_rows(V, std::vector<float>(H));

    for (int tok = 0; tok < V; ++tok) {
        for (int b = 0; b < glimmer::kQ4kEmbedSuperblocks; ++b) {
            const uint16_t d_bits = f32_to_fp16_bits(0.002f * static_cast<float>((tok % 5) + 1));
            const uint16_t m_bits = f32_to_fp16_bits(0.001f * static_cast<float>((b % 7) + 1));
            int sc[8], mn[8];
            for (int s = 0; s < 8; ++s) {
                sc[s] = static_cast<int>(rng() & 63u);
                mn[s] = static_cast<int>(rng() & 63u);
            }
            uint8_t q[256];
            for (int i = 0; i < 256; ++i) q[i] = static_cast<uint8_t>(rng() & 15u);
            uint8_t* blk = table.data() + static_cast<size_t>(tok) * glimmer::kQ4kEmbedRowBytes +
                           static_cast<size_t>(b) * 144u;
            build_q4k_block(blk, d_bits, m_bits, sc, mn, q);
        }
        require(glimmer::dequant_q4k_row_f32(
                    table.data() + static_cast<size_t>(tok) * glimmer::kQ4kEmbedRowBytes,
                    H, ref_rows[static_cast<size_t>(tok)].data()),
                "ref row decode");
    }

    // Mix valid IDs, negative vision patch IDs (-1, -3), and OOB ID (V).
    const int ids[5] = {0, -1, 7, V, 15};
    constexpr uint16_t kSentinel = 0x3F80u; // 1.0f in BF16
    std::vector<uint16_t> out_raw(5u * H, kSentinel);
    require(glimmer::embed_lookup_q4k_host_bf16(
                table.data(), ids, 5, V, H, out_raw.data(), /*raw=*/true),
            "raw lookup failed");

    for (int r = 0; r < 5; ++r) {
        const uint16_t* dst = out_raw.data() + static_cast<size_t>(r) * H;
        if (ids[r] < 0 || ids[r] >= V) {
            for (int i = 0; i < H; ++i) {
                require(dst[i] == kSentinel, "skipped row was overwritten");
            }
        } else {
            const auto& rr = ref_rows[static_cast<size_t>(ids[r])];
            for (int i = 0; i < H; ++i) {
                require(dst[i] == glimmer::f32_to_bf16_rn_host(rr[static_cast<size_t>(i)]),
                        "raw BF16 mismatch");
            }
        }
    }

    // Unit RMSNorm verification (T=1 and T=5).
    std::vector<uint16_t> out_norm(5u * H, kSentinel);
    require(glimmer::embed_lookup_q4k_host_bf16(
                table.data(), ids, 5, V, H, out_norm.data(), /*raw=*/false),
            "rmsnorm lookup failed");
    for (int r : {0, 2, 4}) {
        const uint16_t* dst = out_norm.data() + static_cast<size_t>(r) * H;
        double sum_sq = 0.0;
        for (int i = 0; i < H; ++i) {
            const float x = glimmer::bf16_bits_to_f32_host(dst[i]);
            require(std::isfinite(x), "nonfinite normalized embedding");
            sum_sq += static_cast<double>(x) * static_cast<double>(x);
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(H));
        require(std::abs(rms - 1.0) < 0.01, "normalized row RMS not ~1.0: " + std::to_string(rms));
    }
    // Negative ID row still untouched in normalized mode.
    for (int i = 0; i < H; ++i) {
        require(out_norm[static_cast<size_t>(H + i)] == kSentinel, "negative ID overwritten in norm mode");
    }
}

void test_iq3xxs_embed_lookup() {
    constexpr int V = 2;
    constexpr int H = glimmer::kQ4kEmbedHidden;
    constexpr size_t kRowBytes = glimmer::kIq3xxsEmbedRowBytes;
    require(glimmer::embed_table_bytes(202048, H, 18) == 202048ull * kRowBytes,
            "IQ3_XXS embed bytes mismatch");
    require(glimmer::embed_table_bytes(V, 100, 18) == 0ull,
            "unaligned IQ3_XXS hidden must return 0");
    require(std::string(glimmer::embed_qtype_name(18)) == "IQ3_XXS", "qtype name IQ3_XXS");

    std::mt19937 rng(0x1C3u);
    std::vector<uint8_t> table(static_cast<size_t>(V) * kRowBytes);
    for (int r = 0; r < V; ++r) {
        uint8_t* row = table.data() + static_cast<size_t>(r) * kRowBytes;
        for (int b = 0; b < glimmer::kIq3xxsEmbedSuperblocks; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * glimmer::kIq3xxsSuperblockBytes;
            blk[0] = 0x00;  // d = 0.5 as FP16 0x3800
            blk[1] = 0x38;
            for (int i = 2; i < glimmer::kIq3xxsSuperblockBytes; ++i) {
                blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        }
    }

    std::vector<float> expected(static_cast<size_t>(V) * H);
    const uint32_t* grid = strata::nemochonk::iq::iq3xxs_grid;
    const uint8_t* signs = strata::nemochonk::iq::ksigns_iq2xs;
    for (int r = 0; r < V; ++r) {
        const uint8_t* row = table.data() + static_cast<size_t>(r) * kRowBytes;
        float* out = expected.data() + static_cast<size_t>(r) * H;
        for (int b = 0; b < glimmer::kIq3xxsEmbedSuperblocks; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * glimmer::kIq3xxsSuperblockBytes;
            const float d = 0.5f;
            const uint8_t* qs = blk + 2;
            const uint8_t* ss = blk + 66;
            float* y = out + static_cast<size_t>(b) * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = static_cast<uint32_t>(ss[ib * 4 + 0]) |
                                     (static_cast<uint32_t>(ss[ib * 4 + 1]) << 8) |
                                     (static_cast<uint32_t>(ss[ib * 4 + 2]) << 16) |
                                     (static_cast<uint32_t>(ss[ib * 4 + 3]) << 24);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sgn = signs[(aux >> (7 * l)) & 127u];
                    const uint32_t g0 = grid[qs[l * 2 + 0]];
                    const uint32_t g1 = grid[qs[l * 2 + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const float m0 = db * static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                        const float m1 = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                        y[j] = ((sgn >> j) & 1u) ? -m0 : m0;
                        y[j + 4] = ((sgn >> (j + 4)) & 1u) ? -m1 : m1;
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
    }

    std::vector<int> ids = {1, 0, -1, V};
    std::vector<float> out_f(ids.size() * H, 0.0f);
    require(glimmer::embed_lookup_iq3xxs_host_f32(
                table.data(), ids.data(), static_cast<int>(ids.size()), V, H, out_f.data(), true),
            "IQ3_XXS raw lookup failed");
    for (size_t r = 0; r < ids.size(); ++r) {
        if (ids[r] < 0 || ids[r] >= V) continue;
        const float* want = expected.data() + static_cast<size_t>(ids[r]) * H;
        const float* got = out_f.data() + r * H;
        for (int i = 0; i < H; ++i) {
            require(got[i] == want[i], "IQ3_XXS dequant mismatch");
        }
    }
    std::vector<float> out_norm(ids.size() * H, 0.0f);
    require(glimmer::embed_lookup_iq3xxs_host_f32(
                table.data(), ids.data(), static_cast<int>(ids.size()), V, H, out_norm.data(), false),
            "IQ3_XXS normalized lookup failed");
    for (size_t r : {0u, 1u}) {
        const float* got = out_norm.data() + r * H;
        double sum = 0.0;
        for (int i = 0; i < H; ++i) {
            require(std::isfinite(got[i]), "nonfinite normalized IQ3_XXS embedding");
            sum += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        }
        const double rms = std::sqrt(sum / static_cast<double>(H));
        require(std::abs(rms - 1.0) < 0.01, "IQ3_XXS normalized row RMS not ~1.0");
    }
}

void test_sm86_vram_planner_and_ubatch() {
    constexpr int V = 202048;
    constexpr int H = 6656;
    const uint64_t bf16_bytes = glimmer::embed_table_bytes(V, H, 30);
    const uint64_t q4k_bytes = glimmer::embed_table_bytes(V, H, 12);
    require(bf16_bytes == 2689662976ull, "BF16 embed bytes mismatch");
    require(q4k_bytes == 756467712ull, "Q4_K embed bytes mismatch");
    require(bf16_bytes - q4k_bytes == 1933195264ull, "exact -1.8004 GiB saving mismatch");
    require(glimmer::embed_table_bytes(V, 100, 12) == 0ull, "unaligned Q4_K hidden must return 0");
    require(std::string(glimmer::embed_qtype_name(12)) == "Q4_K", "qtype name Q4_K");
    require(std::string(glimmer::embed_qtype_name(30)) == "BF16", "qtype name BF16");

    // Verify parse_ubatch strict validation.
    for (int good : {16, 64, 128, 256, 512}) {
        int parsed = 0;
        const std::string s = std::to_string(good);
        require(glimmer::parse_ubatch(s.c_str(), parsed) && parsed == good, "valid ubatch rejected: " + s);
    }
    for (const char* bad : {"", "0", "-128", "32", "100", "1024", "128x", " 128", "128 ", "99999999"}) {
        int parsed = 777;
        require(!glimmer::parse_ubatch(bad, parsed) && parsed == 777,
                std::string("invalid ubatch accepted: ") + bad);
    }
    {
        int parsed = 777;
        require(!glimmer::parse_ubatch(nullptr, parsed) && parsed == 777, "nullptr ubatch accepted");
    }

    // Compute scratch delta 512 -> 128.
    const double scratch512 = glimmer::estimate_compute_scratch_bytes(512, 1, false) / 1048576.0;
    const double scratch128 = glimmer::estimate_compute_scratch_bytes(128, 1, false) / 1048576.0;
    require(std::abs((scratch512 - scratch128) - 84.375) < 1e-6, "no-draft 512->128 scratch delta");
    const double scratch512_d = glimmer::estimate_compute_scratch_bytes(512, 1, true) / 1048576.0;
    const double scratch128_d = glimmer::estimate_compute_scratch_bytes(128, 1, true) / 1048576.0;
    require(std::abs((scratch512_d - scratch128_d) - 108.75) < 1e-6, "draft 512->128 scratch delta");

    // 12 GiB tight VRAM with --gpu-embed: IQ3_XXS non-embed weights = 9462.5 MiB.
    constexpr double kMiB = 1048576.0;
    const double base_iq3_bytes = 9462.5 * kMiB;

    glimmer::FitMemoryInput in_12g_bf16;
    in_12g_bf16.budget_mib = 12288.0;
    in_12g_bf16.rank_weights_bytes = base_iq3_bytes + static_cast<double>(bf16_bytes);
    in_12g_bf16.devices = 1;
    in_12g_bf16.requested_capacity = 262144;
    in_12g_bf16.allow_step_down = true;
    in_12g_bf16.requested_kv = glimmer::KvChoice::Auto;
    const auto plan_12g_bf16 = glimmer::plan_gguf_memory(in_12g_bf16);
    require(!plan_12g_bf16.ok, "12G + BF16 --gpu-embed must exceed 12G budget");

    glimmer::FitMemoryInput in_12g_q4k = in_12g_bf16;
    in_12g_q4k.rank_weights_bytes = base_iq3_bytes + static_cast<double>(q4k_bytes);
    const auto plan_12g_q4k = glimmer::plan_gguf_memory(in_12g_q4k);
    require(plan_12g_q4k.ok, "12G + Q4_K E4 --gpu-embed must fit inside 12G budget");
    require(plan_12g_q4k.batch == 128, "12G tight VRAM auto-preset must select ubatch=128");
    require(plan_12g_q4k.capacity >= 65536, "12G + Q4_K E4 --gpu-embed must grant >= 64K context");

    // 14 GiB FP8 with --gpu-embed: BF16 steps down to 65536, Q4_K E4 keeps full 262144!
    glimmer::FitMemoryInput in_14g_bf16;
    in_14g_bf16.budget_mib = 14336.0;
    in_14g_bf16.rank_weights_bytes = base_iq3_bytes + static_cast<double>(bf16_bytes);
    in_14g_bf16.devices = 1;
    in_14g_bf16.requested_capacity = 262144;
    in_14g_bf16.allow_step_down = true;
    in_14g_bf16.requested_kv = glimmer::KvChoice::Fp8;
    const auto plan_14g_bf16 = glimmer::plan_gguf_memory(in_14g_bf16);
    require(plan_14g_bf16.ok && plan_14g_bf16.capacity == 65536, "14G FP8 BF16 --gpu-embed -> 65536");

    glimmer::FitMemoryInput in_14g_q4k = in_14g_bf16;
    in_14g_q4k.rank_weights_bytes = base_iq3_bytes + static_cast<double>(q4k_bytes);
    const auto plan_14g_q4k = glimmer::plan_gguf_memory(in_14g_q4k);
    require(plan_14g_q4k.ok && plan_14g_q4k.capacity == 262144, "14G FP8 Q4_K E4 --gpu-embed -> 262144");

    // 24 GiB default MUST remain ubatch=512 (zero slowdown on 24 GB cards!).
    glimmer::FitMemoryInput in_24g = in_12g_q4k;
    in_24g.budget_mib = 24000.0;
    const auto plan_24g = glimmer::plan_gguf_memory(in_24g);
    require(plan_24g.ok && plan_24g.batch == 512 && plan_24g.capacity == 262144,
            "24G default must keep ubatch=512 and 262144 context");
    require(plan_24g.choice == glimmer::KvChoice::Q8, "24G GGUF auto KV must stay Q8");
    require(plan_24g.compute_scratch_mib > plan_12g_q4k.compute_scratch_mib + 80.0,
            "compute_scratch_mib telemetry must reflect 512 vs 128 savings");

    // ubatch > capacity boundary: SM86 clamps effective prefill batch to <= capacity.
    require(glimmer::clamp_prefill_batch_to_capacity(512, 64) == 64, "clamp 512 to 64");
    require(glimmer::clamp_prefill_batch_to_capacity(512, 32) == 16, "clamp 512 to 32 -> 16");
    require(glimmer::clamp_prefill_batch_to_capacity(256, 200) == 128, "clamp 256 to 200 -> 128");
    require(glimmer::clamp_prefill_batch_to_capacity(512, 512) == 512, "clamp 512 to 512 -> 512");
    require(glimmer::clamp_prefill_batch_to_capacity(128, 262144) == 128, "clamp 128 to 262144 -> 128");

    glimmer::FitMemoryInput in_small_ctx = in_24g;
    in_small_ctx.requested_capacity = 64;
    in_small_ctx.forced_batch = 512;
    in_small_ctx.allow_step_down = false;
    const auto plan_small_ctx = glimmer::plan_gguf_memory(in_small_ctx);
    require(plan_small_ctx.ok && plan_small_ctx.batch == 64 && plan_small_ctx.capacity == 64,
            "SM86 planner must clamp forced ubatch=512 down to 64 when capacity=64");
}

void test_portable_planner_and_protocol() {
    using namespace strata::glimmer;

    const uint64_t bf16_b = estimate_glimmer_embed_bytes(202048, 6656, 30);
    const uint64_t q4k_b = estimate_glimmer_embed_bytes(202048, 6656, 12);
    require(bf16_b == 2689662976ull, "portable BF16 embed bytes");
    require(q4k_b == 756467712ull, "portable Q4_K embed bytes");
    require(bf16_b - q4k_b == 1933195264ull, "portable -1.80 GiB delta");

    // Portable --ubatch contract: strict multiples of 64 in [64, 4096].
    for (int good : {64, 128, 256, 512, 1024, 2048, 4096}) {
        require(is_valid_portable_ubatch(good), "portable ubatch should accept " + std::to_string(good));
    }
    for (int bad : {-64, 0, 16, 32, 63, 65, 127, 129, 300, 4160, 8192}) {
        require(!is_valid_portable_ubatch(bad), "portable ubatch must reject " + std::to_string(bad));
    }

    require(cli_option_arity("--ubatch") == 1, "cli_option_arity(--ubatch) must be 1");
    require(cli_option_arity("--prefill-chunk") == 1, "cli_option_arity(--prefill-chunk) must be 1");

    auto make_12g_req = [&](int qtype, uint64_t emb_bytes, bool in_vram) {
        GlimmerPlacementRequest req{};
        req.n_gpus = 1;
        req.vram_bytes[0] = 12ull * kGiB;
        req.sm_major = 8;
        req.sm_minor = 6;
        req.sm_count = 28;
        req.host_ram_available_bytes = 32ull * kGiB;
        req.total_active_bytes = 8900ull * kMiB;
        req.head_and_norms_bytes = 680ull * kMiB;
        req.draft_policy = GlimmerDraftPolicy::Off;
        req.requested_ctx = 131072;
        req.requested_parallel = 1;
        req.token_embd_qtype = qtype;
        req.token_embd_bytes = emb_bytes;
        req.token_embd_in_vram = in_vram;
        return req;
    };

    const auto p_bf16 = plan_glimmer_placement(make_12g_req(30, bf16_b, true));
    const auto p_q4k = plan_glimmer_placement(make_12g_req(12, q4k_b, true));
    require(p_bf16.token_embd_vram_bytes == bf16_b, "BF16 token_embd_vram_bytes");
    require(p_q4k.token_embd_vram_bytes == q4k_b, "Q4_K token_embd_vram_bytes");
    require(p_q4k.total_cpu_ffn_bytes == 0 && p_bf16.total_cpu_ffn_bytes > 0,
            "Q4_K E4 --gpu-embed eliminates CPU FFN spill on 12 GiB vs BF16");
    require(p_bf16.prefill_chunk == 128, "tight 12 GiB BF16 overflow must auto-select prefill_chunk=128");

    // Larger IQ3_XXS active weights + 256K ctx on 12 GiB with Q4_K E4: 256 overflows -> auto prefill_chunk=128.
    auto req_12g_256k = make_12g_req(12, q4k_b, true);
    req_12g_256k.total_active_bytes = 9462ull * kMiB;
    req_12g_256k.requested_ctx = 262144;
    const auto p_12g_256k = plan_glimmer_placement(req_12g_256k);
    require(p_12g_256k.prefill_chunk == 128, "tight 12 GiB 256K Q4_K overflow must auto-select prefill_chunk=128");
    require(p_12g_256k.compute_scratch_bytes == estimate_prefill_scratch_bytes(128),
            "compute_scratch_bytes must track prefill_chunk=128");

    // 24 GiB card with Q4_K E4 keeps large prefill_chunk (no slowdown!).
    auto req_24g = make_12g_req(12, q4k_b, true);
    req_24g.vram_bytes[0] = 24ull * kGiB;
    req_24g.sm_count = 82;
    const auto p_24g = plan_glimmer_placement(req_24g);
    require(p_24g.total_cpu_ffn_bytes == 0, "24G + Q4_K E4 keeps 100% FFN in VRAM");
    require(p_24g.prefill_chunk >= 1024, "24G default prefill_chunk must not shrink to 128");

    // Portable ubatch > ctx boundary clamps prefill_chunk cleanly to plan.ctx (min ctx is 4096).
    auto req_small_ctx = req_24g;
    req_small_ctx.requested_ctx = 4096;
    req_small_ctx.prefill_chunk_override = 8192;
    const auto p_small_ctx = plan_glimmer_placement(req_small_ctx);
    require(p_small_ctx.ctx == 4096 && p_small_ctx.prefill_chunk == 4096,
            "portable planner must clamp prefill_chunk_override=8192 to ctx=4096");

    // Dual-GPU safety: solo GPU gather is single-GPU only, so token_embd_in_vram=true on 2 GPUs
    // must keep token_embd on host (0 VRAM on GPU 0) and preserve balanced dual-GPU layer split.
    auto req_2gpu_host = make_12g_req(12, q4k_b, false);
    req_2gpu_host.n_gpus = 2;
    req_2gpu_host.vram_bytes[0] = 12ull * kGiB;
    req_2gpu_host.vram_bytes[1] = 12ull * kGiB;
    auto req_2gpu_flag = req_2gpu_host;
    req_2gpu_flag.token_embd_in_vram = true;
    const auto p_2gpu_host = plan_glimmer_placement(req_2gpu_host);
    const auto p_2gpu_flag = plan_glimmer_placement(req_2gpu_flag);
    require(p_2gpu_flag.token_embd_vram_bytes == 0, "2-GPU portable must not count token_embd in VRAM");
    require(p_2gpu_flag.token_embd_host_bytes == q4k_b, "2-GPU portable must keep token_embd on host");
    require(p_2gpu_flag.split_layer == p_2gpu_host.split_layer,
            "2-GPU portable --gpu-embed must not disturb dual-GPU layer split");
}

} // namespace

int main() {
    try {
        test_scale_min_bit_exact();
        test_dequant_row_bit_exact();
        test_host_lookup_raw_rmsnorm_and_negative_ids();
        test_iq3xxs_embed_lookup();
        test_sm86_vram_planner_and_ubatch();
        test_portable_planner_and_protocol();
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    std::cout << "test_embed_q4k: ALL PASSED\n";
    return 0;
}
