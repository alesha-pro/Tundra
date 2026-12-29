// SPDX-License-Identifier: MIT
// src/core/fitq_loader.cpp - Thin bridge loading FITQ 2.0 and deprecated FITQ 1.0 checkpoints into
// Tundra's WeightTable, NativeHead, NativeEmbed, and FitqMoeStore via model-agnostic strata_fitq.
#include "strata/core/fitq_loader.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"

#if defined(STRATA_FITQ_HAVE_CUDA)
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace strata::core {

using strata::artifact::fitq::FitqArchive;
using strata::artifact::fitq::FitqKind;
using strata::artifact::fitq::FitqTensor;
using strata::quant::fitq::FitqCode;
using strata::quant::fitq::TileOrder;
using strata::quant::fitq::f16_to_f32;
using strata::quant::fitq::f32_to_f16;

namespace {

inline uint64_t align_up_256(uint64_t n) noexcept { return (n + 255ull) & ~255ull; }

inline uint64_t q8_0_bytes(int64_t n_rows, int64_t n_cols) noexcept {
    return static_cast<uint64_t>((n_rows * n_cols) / 32) * 34ull;
}

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Qwen4 GDN split-head permutation: gguf_head j reads hf_head gdn_head_perm(j).
inline int gdn_head_perm(int j, int n_v_heads) noexcept {
    const int half = n_v_heads / 2;
    return (j < half) ? (2 * j) : (2 * (j - half) + 1);
}

bool read_exact_as_f32(const FitqArchive& archive, const std::string& name, size_t expected_n,
                       std::vector<float>& out, std::string& err) {
    const FitqTensor* t = archive.find(name);
    if (!t) {
        err = "FITQ: missing tensor '" + name + "'";
        return false;
    }
    if (!archive.decode_tensor_f32(name, out, err)) return false;
    if (expected_n > 0 && out.size() != expected_n) {
        err = "FITQ: tensor '" + name + "' element count mismatch (got " + std::to_string(out.size()) +
              ", expected " + std::to_string(expected_n) + ")";
        return false;
    }
    return true;
}

bool read_exact_as_bf16(const FitqArchive& archive, const std::string& name, size_t expected_n,
                        std::vector<uint16_t>& out, std::string& err) {
    const FitqTensor* t = archive.find(name);
    if (!t) {
        err = "FITQ: missing tensor '" + name + "'";
        return false;
    }
    if (t->kind == FitqKind::Exact && t->dtype == "BF16") {
        std::vector<uint8_t> raw;
        if (!archive.read_part_bytes(t->data, raw, err)) return false;
        const size_t n = raw.size() / 2u;
        if (expected_n > 0 && n != expected_n) {
            err = "FITQ: BF16 tensor '" + name + "' count mismatch";
            return false;
        }
        out.resize(n);
        std::memcpy(out.data(), raw.data(), raw.size());
        return true;
    }
    std::vector<float> f;
    if (!read_exact_as_f32(archive, name, expected_n, f, err)) return false;
    out.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) out[i] = f32_to_bf16_rne(f[i]);
    return true;
}

// Host Q8_0 row quantization for embeddings (exact 32-element Q8_0 blocks, 34 B/block).
void quantize_rows_f32_to_q8_0(const float* src, uint8_t* dst, int64_t n_rows, int64_t n_cols) noexcept {
    const int64_t n_blk = n_cols / 32;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float* row = src + r * n_cols;
        uint8_t* out_row = dst + static_cast<size_t>(r) * static_cast<size_t>(n_blk) * 34u;
        for (int64_t b = 0; b < n_blk; ++b) {
            const float* xb = row + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float av = std::fabs(xb[i]);
                if (av > amax) amax = av;
            }
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* blk = out_row + static_cast<size_t>(b) * 34u;
            const uint16_t dh = f32_to_f16(d);
            std::memcpy(blk, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                float q = std::nearbyintf(xb[i] * inv);
                if (q < -127.0f) q = -127.0f;
                if (q > 127.0f) q = 127.0f;
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q)));
            }
        }
    }
}

}  // namespace

bool fitq_find_ple_shards(const FitqArchive& archive, std::vector<std::string>& out_tensor_names) {
    out_tensor_names.clear();
    struct Entry {
        int shard_num;
        std::string name;
    };
    std::vector<Entry> found;
    for (const auto& name : archive.tensor_order()) {
        const FitqTensor* t = archive.find(name);
        if (!t || (t->kind != FitqKind::Int8Row && t->kind != FitqKind::PackedRow && t->kind != FitqKind::Exact)) continue;
        if (name.find("ngram_embedding") == std::string::npos) continue;
        int idx = 0;
        const size_t pos = name.find("shard_");
        if (pos != std::string::npos) {
            idx = std::atoi(name.c_str() + pos + 6);
        }
        found.push_back(Entry{idx, name});
    }
    if (found.empty()) return false;
    std::sort(found.begin(), found.end(), [](const Entry& a, const Entry& b) {
        if (a.shard_num != b.shard_num) return a.shard_num < b.shard_num;
        return a.name < b.name;
    });
    out_tensor_names.reserve(found.size());
    for (auto& e : found) out_tensor_names.push_back(std::move(e.name));
    return true;
}

bool fitq_read_ple_consts(const FitqArchive& archive, strata::kernels::PleConsts& out, std::string& err) {
    out = strata::kernels::ple_artifact_consts();
    std::string off_name, voc_name;
    for (const auto& name : archive.tensor_order()) {
        if (name.find("ngram_heads_offsets") != std::string::npos) off_name = name;
        if (name.find("ngram_heads_vocab_sizes") != std::string::npos) voc_name = name;
    }
    if (off_name.empty() || voc_name.empty()) return true;  // keep compiled defaults

    auto read_u64_vec = [&](const std::string& name, uint64_t* dst, size_t n) -> bool {
        const FitqTensor* t = archive.find(name);
        if (!t || t->kind != FitqKind::Exact) return false;
        std::vector<uint8_t> raw;
        if (!archive.read_part_bytes(t->data, raw, err)) return false;
        if (t->dtype == "I64" || t->dtype == "U64") {
            if (raw.size() != n * 8u) return false;
            std::memcpy(dst, raw.data(), n * 8u);
            return true;
        }
        if (t->dtype == "I32" || t->dtype == "U32") {
            if (raw.size() != n * 4u) return false;
            const auto* p = reinterpret_cast<const uint32_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(p[i]);
            return true;
        }
        return false;
    };

    if (!read_u64_vec(off_name, out.offset, strata::kernels::PLE_N_HEADS) ||
        !read_u64_vec(voc_name, out.vocab, strata::kernels::PLE_N_HEADS)) {
        err = "FITQ: malformed PLE hash constant tensors";
        return false;
    }
    return true;
}

#if defined(STRATA_FITQ_HAVE_CUDA)

namespace {

inline bool ck_cuda(cudaError_t rc, const char* what, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("FITQ CUDA ") + what + ": " + cudaGetErrorString(rc);
    return false;
}

bool upload_fitq_tensor_to_device(
    const FitqArchive& archive,
    const FitqTensor& t,
    const uint32_t* d_sign_in_shared,
    void* d_buf,
    size_t d_buf_bytes,
    strata::kernels::fitq::FitqDeviceMatrix& out,
    cudaStream_t stream,
    std::string& err) {
    std::vector<uint8_t> w_raw, sr_raw, sin_raw, sout_raw;
    const auto& w_loc = (t.kind == FitqKind::Plain8) ? t.u8 : t.streams;
    if (!archive.read_part_bytes(w_loc, w_raw, err)) return false;
    if (!archive.read_part_bytes(t.s_row, sr_raw, err)) return false;

    const uint32_t* h_sin = nullptr;
    if (t.rot_in > 1u && d_sign_in_shared == nullptr) {
        const FitqTensor* st = archive.find(t.sign_in);
        if (!st || !archive.read_part_bytes(st->bits, sin_raw, err)) {
            err = "FITQ: missing sign_in '" + t.sign_in + "' for '" + t.name + "'";
            return false;
        }
        h_sin = reinterpret_cast<const uint32_t*>(sin_raw.data());
    }
    const uint32_t* h_sout = nullptr;
    if (t.rot_out > 1u) {
        if (!archive.read_part_bytes(t.out_signs, sout_raw, err)) return false;
        h_sout = reinterpret_cast<const uint32_t*>(sout_raw.data());
    }

    strata::kernels::fitq::FitqUploadMatrixDesc u{};
    u.code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
    u.src_order = t.tile_order;
    u.N = static_cast<uint32_t>(t.shape[0]);
    u.K = static_cast<uint32_t>(t.shape[1]);
    u.rot_in = t.rot_in;
    u.rot_out = t.rot_out;
    u.a8_block_size = static_cast<uint32_t>(archive.a8_block_size());
    u.unit = t.unit;
    u.h_weights = w_raw.data();
    u.weight_bytes = w_raw.size();
    u.h_srow_fp32 = t.s_row_is_fp32 ? reinterpret_cast<const float*>(sr_raw.data()) : nullptr;
    u.h_srow_fp16 = t.s_row_is_fp32 ? nullptr : reinterpret_cast<const uint16_t*>(sr_raw.data());
    u.h_sign_in = h_sin;
    u.h_sign_out = h_sout;
    u.d_sign_in_shared = d_sign_in_shared;

    return strata::kernels::fitq::fitq_upload_matrix(u, d_buf, d_buf_bytes, out, stream, err);
}

// Decode a single FITQ matrix (packed, plain8, or exact) into row-major FP32 on GPU.
bool decode_fitq_matrix_to_gpu_f32(
    const FitqArchive& archive,
    const FitqTensor& t,
    float* d_out_f32,
    cudaStream_t stream,
    std::string& err) {
    if (t.kind == FitqKind::Exact) {
        std::vector<float> h_f;
        if (!archive.decode_tensor_f32(t.name, h_f, err)) return false;
        if (!ck_cuda(cudaMemcpyAsync(d_out_f32, h_f.data(), h_f.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, stream), "upload exact f32", err)) return false;
        return ck_cuda(cudaStreamSynchronize(stream), "sync exact f32", err);
    }
    strata::kernels::fitq::FitqUploadMatrixDesc probe{};
    probe.code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
    probe.N = static_cast<uint32_t>(t.shape[0]);
    probe.K = static_cast<uint32_t>(t.shape[1]);
    probe.rot_in = t.rot_in;
    probe.rot_out = t.rot_out;
    // Dummy non-null pointers for size calculation
    uint32_t dummy_u32 = 0;
    probe.h_sign_in = (t.rot_in > 1u) ? &dummy_u32 : nullptr;
    probe.h_sign_out = (t.rot_out > 1u) ? &dummy_u32 : nullptr;
    const size_t tmp_bytes = strata::kernels::fitq::fitq_matrix_device_bytes(probe);
    void* d_tmp = nullptr;
    if (!ck_cuda(cudaMalloc(&d_tmp, tmp_bytes), "malloc tmp fitq", err)) return false;
    strata::kernels::fitq::FitqDeviceMatrix dmat{};
    bool ok = upload_fitq_tensor_to_device(archive, t, nullptr, d_tmp, tmp_bytes, dmat, stream, err);
    if (ok) ok = strata::kernels::fitq::fitq_dequant_matrix_f32(dmat, d_out_f32, stream, err);
    if (ok) ok = ck_cuda(cudaStreamSynchronize(stream), "sync dequant", err);
    cudaFree(d_tmp);
    return ok;
}

// Host-side GDN 32-head permutation on decoded FP32 matrix (only used by Qwen4 GDN layers).
enum class GdnPerm : uint8_t { None = 0, QkvVRows = 1, GateRows = 2, OutCols = 3 };

void apply_gdn_perm_host(std::vector<float>& mat, int64_t N, int64_t K, int n_v_heads, int head_dim, GdnPerm perm) {
    if (perm == GdnPerm::None) return;
    std::vector<float> tmp(mat.size());
    if (perm == GdnPerm::QkvVRows) {
        const int64_t v_off = N - static_cast<int64_t>(n_v_heads) * head_dim;
        std::memcpy(tmp.data(), mat.data(), static_cast<size_t>(v_off * K) * sizeof(float));
        for (int j = 0; j < n_v_heads; ++j) {
            const int pj = gdn_head_perm(j, n_v_heads);
            std::memcpy(tmp.data() + (v_off + static_cast<int64_t>(j) * head_dim) * K,
                        mat.data() + (v_off + static_cast<int64_t>(pj) * head_dim) * K,
                        static_cast<size_t>(head_dim * K) * sizeof(float));
        }
        mat.swap(tmp);
    } else if (perm == GdnPerm::GateRows) {
        for (int j = 0; j < n_v_heads; ++j) {
            const int pj = gdn_head_perm(j, n_v_heads);
            std::memcpy(tmp.data() + static_cast<size_t>(j) * head_dim * K,
                        mat.data() + static_cast<size_t>(pj) * head_dim * K,
                        static_cast<size_t>(head_dim * K) * sizeof(float));
        }
        mat.swap(tmp);
    } else if (perm == GdnPerm::OutCols) {
        for (int64_t r = 0; r < N; ++r) {
            const float* src_r = mat.data() + r * K;
            float* dst_r = tmp.data() + r * K;
            for (int j = 0; j < n_v_heads; ++j) {
                const int pj = gdn_head_perm(j, n_v_heads);
                std::memcpy(dst_r + static_cast<size_t>(j) * head_dim,
                            src_r + static_cast<size_t>(pj) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
        mat.swap(tmp);
    }
}

// Apply 128-block-aligned GDN head permutation directly to compressed FITQ tiles, s_row, sign_in, sign_out.
// Exact because HD == 128 commutes with rot_in == 128, rot_out == 128, and a8_block_size == 128 (or 0).
void permute_fitq_dense_gdn_host(
    const FitqTensor& t,
    std::vector<uint8_t>& w_raw,
    TileOrder& w_order,
    std::vector<uint8_t>& sr_raw,
    std::vector<uint8_t>& sin_raw,
    std::vector<uint8_t>& sout_raw,
    int n_v_heads,
    int head_dim,
    GdnPerm perm) {
    if (perm == GdnPerm::None) return;
    const size_t N = static_cast<size_t>(t.shape[0]);
    const size_t K = static_cast<size_t>(t.shape[1]);
    const size_t hd = static_cast<size_t>(head_dim);
    const size_t sr_elem = t.s_row_is_fp32 ? 4u : 2u;
    const bool is_plain8 = (t.kind == FitqKind::Plain8);

    // Normalize InputMajor [K/16, N/16, W] packed tiles to OutputMajor [N/16, K/16, W] before permuting tile slabs.
    size_t w_words = 0;
    if (!is_plain8) {
        const auto* spec = strata::quant::fitq::code_spec(t.code);
        w_words = spec ? static_cast<size_t>(spec->W) : 0u;
        if (w_order == TileOrder::InputMajor && w_words > 0u) {
            const size_t nt = N >> 4;
            const size_t kt = K >> 4;
            std::vector<uint8_t> norm(w_raw.size());
            const size_t tb = w_words * 4u;
            for (size_t ti = 0; ti < nt; ++ti) {
                for (size_t tj = 0; tj < kt; ++tj) {
                    std::memcpy(norm.data() + (ti * kt + tj) * tb,
                                w_raw.data() + (tj * nt + ti) * tb, tb);
                }
            }
            w_raw.swap(norm);
            w_order = TileOrder::OutputMajor;
        }
    }

    if (perm == GdnPerm::QkvVRows || perm == GdnPerm::GateRows) {
        const size_t v_off = (perm == GdnPerm::QkvVRows) ? (N - static_cast<size_t>(n_v_heads) * hd) : 0u;
        std::vector<uint8_t> w_tmp(w_raw.size());
        if (is_plain8) {
            if (v_off > 0u) std::memcpy(w_tmp.data(), w_raw.data(), v_off * K);
            for (int j = 0; j < n_v_heads; ++j) {
                const size_t pj = static_cast<size_t>(gdn_head_perm(j, n_v_heads));
                std::memcpy(w_tmp.data() + (v_off + static_cast<size_t>(j) * hd) * K,
                            w_raw.data() + (v_off + pj * hd) * K, hd * K);
            }
        } else {
            const size_t kt = K >> 4;
            const size_t row_tile_bytes = kt * w_words * 4u;
            const size_t v_t = v_off >> 4;
            const size_t hd_t = hd >> 4;
            if (v_t > 0u) std::memcpy(w_tmp.data(), w_raw.data(), v_t * row_tile_bytes);
            for (int j = 0; j < n_v_heads; ++j) {
                const size_t pj = static_cast<size_t>(gdn_head_perm(j, n_v_heads));
                std::memcpy(w_tmp.data() + (v_t + static_cast<size_t>(j) * hd_t) * row_tile_bytes,
                            w_raw.data() + (v_t + pj * hd_t) * row_tile_bytes, hd_t * row_tile_bytes);
            }
        }
        w_raw.swap(w_tmp);

        std::vector<uint8_t> sr_tmp(sr_raw.size());
        if (v_off > 0u) std::memcpy(sr_tmp.data(), sr_raw.data(), v_off * sr_elem);
        for (int j = 0; j < n_v_heads; ++j) {
            const size_t pj = static_cast<size_t>(gdn_head_perm(j, n_v_heads));
            std::memcpy(sr_tmp.data() + (v_off + static_cast<size_t>(j) * hd) * sr_elem,
                        sr_raw.data() + (v_off + pj * hd) * sr_elem, hd * sr_elem);
        }
        sr_raw.swap(sr_tmp);

        if (!sout_raw.empty()) {
            const size_t hd_b = hd >> 3;  // 1 bit per output row -> hd/8 bytes
            const size_t v_b = v_off >> 3;
            std::vector<uint8_t> so_tmp(sout_raw.size());
            if (v_b > 0u) std::memcpy(so_tmp.data(), sout_raw.data(), v_b);
            for (int j = 0; j < n_v_heads; ++j) {
                const size_t pj = static_cast<size_t>(gdn_head_perm(j, n_v_heads));
                std::memcpy(so_tmp.data() + v_b + static_cast<size_t>(j) * hd_b,
                            sout_raw.data() + v_b + pj * hd_b, hd_b);
            }
            sout_raw.swap(so_tmp);
        }
    } else if (perm == GdnPerm::OutCols) {
        std::vector<uint8_t> w_tmp(w_raw.size());
        if (is_plain8) {
            for (size_t r = 0; r < N; ++r) {
                const uint8_t* src_r = w_raw.data() + r * K;
                uint8_t* dst_r = w_tmp.data() + r * K;
                for (int j = 0; j < n_v_heads; ++j) {
                    const size_t pj = static_cast<size_t>(gdn_head_perm(j, n_v_heads));
                    std::memcpy(dst_r + static_cast<size_t>(j) * hd, src_r + pj * hd, hd);
                }
            }
        } else {
            const size_t nt = N >> 4;
            const size_t kt = K >> 4;
            const size_t tb = w_words * 4u;
            const size_t hd_t = hd >> 4;
            for (size_t ti = 0; ti < nt; ++ti) {
                const uint8_t* src_r = w_raw.data() + ti * kt * tb;
                uint8_t* dst_r = w_tmp.data() + ti * kt * tb;
                for (int j = 0; j < n_v_heads; ++j) {
                    const size_t pj = static_cast<size_t>(gdn_head_perm(j, n_v_heads));
                    std::memcpy(dst_r + static_cast<size_t>(j) * hd_t * tb,
                                src_r + pj * hd_t * tb, hd_t * tb);
                }
            }
        }
        w_raw.swap(w_tmp);

        if (!sin_raw.empty()) {
            const size_t hd_b = hd >> 3;
            std::vector<uint8_t> si_tmp(sin_raw.size());
            for (int j = 0; j < n_v_heads; ++j) {
                const size_t pj = static_cast<size_t>(gdn_head_perm(j, n_v_heads));
                std::memcpy(si_tmp.data() + static_cast<size_t>(j) * hd_b,
                            sin_raw.data() + pj * hd_b, hd_b);
            }
            sin_raw.swap(si_tmp);
        }
    }
}

}  // namespace

// ---- FitqMoeStore ----
struct FitqMoeStore::Impl {
    int layer_lo = 0;
    int layer_hi = 0;
    uint32_t hidden_dim = 0;
    uint32_t inter_dim = 0;
    uint64_t total_bytes = 0;
    void* d_arena = nullptr;
    void* d_dense_arena = nullptr;
    uint64_t dense_bytes = 0;
    std::vector<strata::kernels::fitq::FitqMoeLayerDevice> layers;
    std::vector<void*> desc_allocs;
    std::vector<void*> sign_allocs;
    std::unordered_map<const void*, strata::kernels::fitq::FitqDeviceMatrix> dense_prefill;
    mutable uint32_t decode_max_m = 0;
    mutable strata::kernels::fitq::FitqWorkspace ws_decode;
    mutable strata::kernels::fitq::FitqWorkspace ws_prefill;
};

FitqMoeStore::FitqMoeStore() : impl_(std::make_unique<Impl>()) {}
FitqMoeStore::~FitqMoeStore() { unload(); }

void FitqMoeStore::unload() noexcept {
    if (!impl_) return;
    impl_->ws_decode.release();
    impl_->ws_prefill.release();
    impl_->decode_max_m = 0;
    impl_->dense_prefill.clear();
    if (impl_->d_dense_arena) { cudaFree(impl_->d_dense_arena); impl_->d_dense_arena = nullptr; }
    impl_->dense_bytes = 0;
    for (void* p : impl_->desc_allocs) cudaFree(p);
    for (void* p : impl_->sign_allocs) cudaFree(p);
    if (impl_->d_arena) cudaFree(impl_->d_arena);
    impl_->desc_allocs.clear();
    impl_->sign_allocs.clear();
    impl_->d_arena = nullptr;
    impl_->layers.clear();
    impl_->total_bytes = 0;
    impl_->layer_lo = impl_->layer_hi = 0;
}

bool FitqMoeStore::loaded() const noexcept { return impl_ && impl_->d_arena != nullptr && !impl_->layers.empty(); }

bool FitqMoeStore::has_layer(int layer) const noexcept {
    return loaded() && layer >= impl_->layer_lo && layer < impl_->layer_hi &&
           impl_->layers[static_cast<size_t>(layer - impl_->layer_lo)].n_experts > 0;
}

uint64_t FitqMoeStore::weight_bytes() const noexcept { return impl_ ? impl_->total_bytes : 0; }

bool FitqMoeStore::prepare_workspace(uint32_t max_tokens, uint32_t top_k, std::string& err) const {
    if (!loaded()) return true;
    const uint32_t chunk_m = std::min<uint32_t>(max_tokens, 64u);
    const uint32_t slots = chunk_m * top_k;
    const uint32_t max_k = std::max(impl_->hidden_dim, impl_->inter_dim);
    const uint32_t n_exp = impl_->layers.empty() ? 256u : impl_->layers[0].n_experts;
    if (!impl_->ws_decode.ensure_act(slots, max_k, 16u, err)) return false;
    if (!impl_->ws_decode.ensure_moe_tmp(chunk_m, top_k, impl_->inter_dim, impl_->hidden_dim, err)) return false;
    if (!impl_->ws_decode.ensure_moe_plan(n_exp, slots, err)) return false;
    impl_->decode_max_m = std::max(impl_->decode_max_m, chunk_m);
    return true;
}

bool FitqMoeStore::load(const FitqArchive& archive, const ModelGeometry& g, int layer_lo, int layer_hi, std::string& err) {
    unload();
    if (!archive.is_open()) { err = "FitqMoeStore::load: archive not open"; return false; }
    if (layer_lo < 0) layer_lo = 0;
    if (layer_hi <= 0 || layer_hi > g.n_layers) layer_hi = static_cast<int>(g.n_layers);

    const std::string& layers_pfx = archive.names().layers.empty() ? "model.language_model.layers." : archive.names().layers;
    const std::string& exp_sub = archive.names().experts.empty() ? "mlp.experts" : archive.names().experts;

    auto find_expert_tensor = [&](int L, int e, std::initializer_list<const char*> suffixes) -> const FitqTensor* {
        const std::string base = layers_pfx + std::to_string(L) + "." + exp_sub + "." + std::to_string(e) + ".";
        for (const char* suf : suffixes) {
            if (const FitqTensor* t = archive.find(base + suf)) return t;
        }
        return nullptr;
    };

    // Pass 1: discover tensors per layer & compute total VRAM needed
    struct LayerPlan {
        bool fused = true;
        std::string shared_gu_sign;
        std::vector<const FitqTensor*> gu, gate, up, dn;
    };
    const int n_loc = layer_hi - layer_lo;
    std::vector<LayerPlan> plans(static_cast<size_t>(n_loc));
    std::unordered_map<std::string, const uint32_t*> shared_signs;
    uint64_t total_arena = 0;

    auto matrix_bytes_of = [&](const FitqTensor* t, bool uses_shared_sign) -> uint64_t {
        strata::kernels::fitq::FitqUploadMatrixDesc d{};
        d.code = (t->kind == FitqKind::Plain8) ? FitqCode::Plain8 : t->code;
        d.N = static_cast<uint32_t>(t->shape[0]);
        d.K = static_cast<uint32_t>(t->shape[1]);
        d.rot_in = t->rot_in;
        d.rot_out = t->rot_out;
        uint32_t dummy = 0;
        d.h_sign_in = (!uses_shared_sign && t->rot_in > 1u) ? &dummy : nullptr;
        d.h_sign_out = (t->rot_out > 1u) ? &dummy : nullptr;
        d.d_sign_in_shared = uses_shared_sign ? &dummy : nullptr;
        return align_up_256(strata::kernels::fitq::fitq_matrix_device_bytes(d));
    };

    for (int L = layer_lo; L < layer_hi; ++L) {
        auto& lp = plans[static_cast<size_t>(L - layer_lo)];
        const FitqTensor* t0_gu = find_expert_tensor(L, 0, {"gate_up_proj.weight", "gate_up_proj", "gate_up.weight", "gate_up", "w13.weight", "w13"});
        lp.fused = (t0_gu != nullptr);
        if (lp.fused) {
            lp.gu.resize(static_cast<size_t>(g.n_expert));
        } else {
            lp.gate.resize(static_cast<size_t>(g.n_expert));
            lp.up.resize(static_cast<size_t>(g.n_expert));
        }
        lp.dn.resize(static_cast<size_t>(g.n_expert));

        bool all_same_gu_sign = true;
        for (int e = 0; e < g.n_expert; ++e) {
            if (lp.fused) {
                const FitqTensor* t = find_expert_tensor(L, e, {"gate_up_proj.weight", "gate_up_proj", "gate_up.weight", "gate_up", "w13.weight", "w13"});
                if (!t) { err = "FitqMoeStore: missing gate_up expert L=" + std::to_string(L) + " e=" + std::to_string(e); return false; }
                lp.gu[static_cast<size_t>(e)] = t;
                if (e == 0) lp.shared_gu_sign = t->sign_in;
                else if (t->sign_in != lp.shared_gu_sign) all_same_gu_sign = false;
            } else {
                const FitqTensor* tg = find_expert_tensor(L, e, {"gate_proj.weight", "gate_proj", "gate.weight", "gate", "w1.weight", "w1"});
                const FitqTensor* tu = find_expert_tensor(L, e, {"up_proj.weight", "up_proj", "up.weight", "up", "w3.weight", "w3"});
                if (!tg || !tu) { err = "FitqMoeStore: missing gate/up expert L=" + std::to_string(L) + " e=" + std::to_string(e); return false; }
                lp.gate[static_cast<size_t>(e)] = tg;
                lp.up[static_cast<size_t>(e)] = tu;
                if (e == 0) lp.shared_gu_sign = tg->sign_in;
                if (tg->sign_in != lp.shared_gu_sign || tu->sign_in != lp.shared_gu_sign) all_same_gu_sign = false;
            }
            const FitqTensor* td = find_expert_tensor(L, e, {"down_proj.weight", "down_proj", "down.weight", "down", "w2.weight", "w2"});
            if (!td) { err = "FitqMoeStore: missing down expert L=" + std::to_string(L) + " e=" + std::to_string(e); return false; }
            lp.dn[static_cast<size_t>(e)] = td;
        }
        if (!all_same_gu_sign) lp.shared_gu_sign.clear();

        for (int e = 0; e < g.n_expert; ++e) {
            if (lp.fused) {
                total_arena += matrix_bytes_of(lp.gu[static_cast<size_t>(e)], !lp.shared_gu_sign.empty());
            } else {
                total_arena += matrix_bytes_of(lp.gate[static_cast<size_t>(e)], !lp.shared_gu_sign.empty());
                total_arena += matrix_bytes_of(lp.up[static_cast<size_t>(e)], !lp.shared_gu_sign.empty());
            }
            total_arena += matrix_bytes_of(lp.dn[static_cast<size_t>(e)], false);
        }
    }

    if (!ck_cuda(cudaMalloc(&impl_->d_arena, total_arena), "malloc FitqMoeStore arena", err)) return false;
    cudaStream_t cs = nullptr;
    if (!ck_cuda(cudaStreamCreate(&cs), "stream FitqMoeStore", err)) { unload(); return false; }

    auto* base = static_cast<uint8_t*>(impl_->d_arena);
    uint64_t cursor = 0;
    impl_->layer_lo = layer_lo;
    impl_->layer_hi = layer_hi;
    impl_->hidden_dim = static_cast<uint32_t>(g.n_embd);
    impl_->inter_dim = static_cast<uint32_t>(g.n_ff);
    impl_->layers.resize(static_cast<size_t>(n_loc));

    auto fill_desc = [](const strata::kernels::fitq::FitqDeviceMatrix& m, strata::kernels::fitq::FitqDeviceExpertDesc& d) {
        const auto* sp = strata::quant::fitq::code_spec(m.code);
        d.code = static_cast<uint8_t>(m.code);
        d.needs_s8_bias = m.needs_s8_bias ? 1u : 0u;
        d.w_words = sp ? static_cast<uint16_t>(sp->W) : 0u;
        d.rot_in = m.rot_in;
        d.rot_out = m.rot_out;
        d.unit = m.unit;
        d.centre = m.centre;
        d.d_weights = m.d_weights;
        d.d_srow = m.d_srow;
        d.d_sign_in = m.d_sign_in;
        d.d_sign_out = m.d_sign_out;
    };

    const auto t0 = std::chrono::steady_clock::now();
    for (int L = layer_lo; L < layer_hi; ++L) {
        const auto& lp = plans[static_cast<size_t>(L - layer_lo)];
        auto& dev_l = impl_->layers[static_cast<size_t>(L - layer_lo)];
        dev_l.n_experts = static_cast<uint32_t>(g.n_expert);
        dev_l.hidden_dim = static_cast<uint32_t>(g.n_embd);
        dev_l.inter_dim = static_cast<uint32_t>(g.n_ff);
        dev_l.a8_block_size = static_cast<uint32_t>(archive.a8_block_size());
        dev_l.fused_gate_up = lp.fused;
        dev_l.interleaved_gate_up = false;

        const uint32_t* d_shared_sin = nullptr;
        if (!lp.shared_gu_sign.empty()) {
            auto it = shared_signs.find(lp.shared_gu_sign);
            if (it == shared_signs.end()) {
                const FitqTensor* st = archive.find(lp.shared_gu_sign);
                std::vector<uint8_t> sbytes;
                if (!st || !archive.read_part_bytes(st->bits, sbytes, err)) {
                    cudaStreamDestroy(cs); unload(); return false;
                }
                void* ds = nullptr;
                if (!ck_cuda(cudaMalloc(&ds, sbytes.size()), "malloc shared sign", err) ||
                    !ck_cuda(cudaMemcpyAsync(ds, sbytes.data(), sbytes.size(), cudaMemcpyHostToDevice, cs),
                             "copy shared sign", err)) {
                    if (ds) cudaFree(ds);
                    cudaStreamDestroy(cs); unload(); return false;
                }
                impl_->sign_allocs.push_back(ds);
                d_shared_sin = static_cast<const uint32_t*>(ds);
                shared_signs.emplace(lp.shared_gu_sign, d_shared_sin);
            } else {
                d_shared_sin = it->second;
            }
            dev_l.shared_gu_rot_in = lp.fused ? lp.gu[0]->rot_in : lp.gate[0]->rot_in;
            dev_l.d_shared_gu_sign_in = d_shared_sin;
        }

        std::vector<strata::kernels::fitq::FitqDeviceExpertDesc> h_gu_d, h_g_d, h_u_d, h_dn_d(static_cast<size_t>(g.n_expert));
        if (lp.fused) {
            dev_l.h_gate_up.resize(static_cast<size_t>(g.n_expert));
            h_gu_d.resize(static_cast<size_t>(g.n_expert));
        } else {
            dev_l.h_gate.resize(static_cast<size_t>(g.n_expert));
            dev_l.h_up.resize(static_cast<size_t>(g.n_expert));
            h_g_d.resize(static_cast<size_t>(g.n_expert));
            h_u_d.resize(static_cast<size_t>(g.n_expert));
        }
        dev_l.h_down.resize(static_cast<size_t>(g.n_expert));

        // Pack the entire layer's experts into one contiguous host staging buffer and upload with ONE H2D copy.
        uint64_t layer_bytes = 0;
        for (int e = 0; e < g.n_expert; ++e) {
            if (lp.fused) {
                layer_bytes += matrix_bytes_of(lp.gu[static_cast<size_t>(e)], d_shared_sin != nullptr);
            } else {
                layer_bytes += matrix_bytes_of(lp.gate[static_cast<size_t>(e)], d_shared_sin != nullptr);
                layer_bytes += matrix_bytes_of(lp.up[static_cast<size_t>(e)], d_shared_sin != nullptr);
            }
            layer_bytes += matrix_bytes_of(lp.dn[static_cast<size_t>(e)], false);
        }
        std::vector<uint8_t> h_stage(static_cast<size_t>(layer_bytes));
        uint64_t loff = 0;

        auto stage_tensor = [&](const FitqTensor& t, const uint32_t* shared_sin, uint64_t slot_bytes,
                                strata::kernels::fitq::FitqDeviceMatrix& out_m) -> bool {
            const auto code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
            const auto* spec = strata::quant::fitq::code_spec(code);
            if (!spec) { err = "FitqMoeStore: invalid code"; return false; }
            const uint32_t N = static_cast<uint32_t>(t.shape[0]);
            const uint32_t K = static_cast<uint32_t>(t.shape[1]);
            const bool is_plain8 = (code == FitqCode::Plain8);
            const auto& w_loc = is_plain8 ? t.u8 : t.streams;

            uint8_t* h_dst = h_stage.data() + loff;
            uint8_t* d_dst = base + cursor + loff;
            size_t sub = 0;

            std::string perr;
            const uint8_t* w_ptr = archive.part_ptr(w_loc, perr);
            std::vector<uint8_t> w_tmp;
            if (!w_ptr) {
                if (!archive.read_part_bytes(w_loc, w_tmp, err)) return false;
                w_ptr = w_tmp.data();
            }
            const size_t w_bytes = static_cast<size_t>(w_loc.size);
            if (!is_plain8 && t.tile_order == strata::quant::fitq::TileOrder::InputMajor) {
                const size_t nt = N / 16u;
                const size_t kt = K / 16u;
                const size_t W = static_cast<size_t>(spec->W);
                const auto* src = reinterpret_cast<const uint32_t*>(w_ptr);
                auto* dst = reinterpret_cast<uint32_t*>(h_dst + sub);
                for (size_t i = 0; i < nt; ++i) {
                    for (size_t j = 0; j < kt; ++j) {
                        std::memcpy(dst + (i * kt + j) * W, src + (j * nt + i) * W, W * sizeof(uint32_t));
                    }
                }
            } else {
                std::memcpy(h_dst + sub, w_ptr, w_bytes);
            }
            const void* d_w = d_dst + sub;
            sub = static_cast<size_t>(align_up_256(sub + w_bytes));

            const uint8_t* sr_ptr = archive.part_ptr(t.s_row, perr);
            std::vector<uint8_t> sr_tmp;
            if (!sr_ptr) {
                if (!archive.read_part_bytes(t.s_row, sr_tmp, err)) return false;
                sr_ptr = sr_tmp.data();
            }
            if (t.s_row_is_fp32) {
                std::memcpy(h_dst + sub, sr_ptr, static_cast<size_t>(N) * sizeof(float));
            } else {
                const auto* s16 = reinterpret_cast<const uint16_t*>(sr_ptr);
                auto* s32 = reinterpret_cast<float*>(h_dst + sub);
                for (uint32_t r = 0; r < N; ++r) s32[r] = f16_to_f32(s16[r]);
            }
            const float* d_sr = reinterpret_cast<const float*>(d_dst + sub);
            sub = static_cast<size_t>(align_up_256(sub + static_cast<size_t>(N) * sizeof(float)));

            const uint32_t* d_sin = shared_sin;
            if (t.rot_in > 1u && d_sin == nullptr) {
                const FitqTensor* st = archive.find(t.sign_in);
                if (!st) { err = "FitqMoeStore: missing sign_in " + t.sign_in; return false; }
                const size_t sb = static_cast<size_t>(st->bits.size);
                if (!archive.read_part(st->bits, h_dst + sub, err)) return false;
                d_sin = reinterpret_cast<const uint32_t*>(d_dst + sub);
                sub = static_cast<size_t>(align_up_256(sub + sb));
            }

            const uint32_t* d_sout = nullptr;
            if (t.rot_out > 1u) {
                const size_t sb = static_cast<size_t>(t.out_signs.size);
                if (!archive.read_part(t.out_signs, h_dst + sub, err)) return false;
                d_sout = reinterpret_cast<const uint32_t*>(d_dst + sub);
                sub = static_cast<size_t>(align_up_256(sub + sb));
            }

            out_m.code = code;
            out_m.N = N;
            out_m.K = K;
            out_m.rot_in = t.rot_in;
            out_m.rot_out = t.rot_out;
            out_m.a8_block_size = static_cast<uint32_t>(archive.a8_block_size());
            out_m.unit = is_plain8 ? 1.0f : t.unit;
            out_m.centre = spec->centre();
            out_m.needs_s8_bias = spec->needs_s8_bias;
            out_m.d_weights = d_w;
            out_m.d_srow = d_sr;
            out_m.d_sign_in = d_sin;
            out_m.d_sign_out = d_sout;
            loff += slot_bytes;
            return true;
        };

        for (int e = 0; e < g.n_expert; ++e) {
            if (lp.fused) {
                const uint64_t b = matrix_bytes_of(lp.gu[static_cast<size_t>(e)], d_shared_sin != nullptr);
                if (!stage_tensor(*lp.gu[static_cast<size_t>(e)], d_shared_sin, b, dev_l.h_gate_up[static_cast<size_t>(e)])) {
                    cudaStreamDestroy(cs); unload(); return false;
                }
                fill_desc(dev_l.h_gate_up[static_cast<size_t>(e)], h_gu_d[static_cast<size_t>(e)]);
            } else {
                const uint64_t bg = matrix_bytes_of(lp.gate[static_cast<size_t>(e)], d_shared_sin != nullptr);
                if (!stage_tensor(*lp.gate[static_cast<size_t>(e)], d_shared_sin, bg, dev_l.h_gate[static_cast<size_t>(e)])) {
                    cudaStreamDestroy(cs); unload(); return false;
                }
                fill_desc(dev_l.h_gate[static_cast<size_t>(e)], h_g_d[static_cast<size_t>(e)]);

                const uint64_t bu = matrix_bytes_of(lp.up[static_cast<size_t>(e)], d_shared_sin != nullptr);
                if (!stage_tensor(*lp.up[static_cast<size_t>(e)], d_shared_sin, bu, dev_l.h_up[static_cast<size_t>(e)])) {
                    cudaStreamDestroy(cs); unload(); return false;
                }
                fill_desc(dev_l.h_up[static_cast<size_t>(e)], h_u_d[static_cast<size_t>(e)]);
            }
            const uint64_t bd = matrix_bytes_of(lp.dn[static_cast<size_t>(e)], false);
            if (!stage_tensor(*lp.dn[static_cast<size_t>(e)], nullptr, bd, dev_l.h_down[static_cast<size_t>(e)])) {
                cudaStreamDestroy(cs); unload(); return false;
            }
            fill_desc(dev_l.h_down[static_cast<size_t>(e)], h_dn_d[static_cast<size_t>(e)]);
        }

        if (!ck_cuda(cudaMemcpy(base + cursor, h_stage.data(), static_cast<size_t>(layer_bytes), cudaMemcpyHostToDevice),
                     "upload FitqMoeStore layer", err)) {
            cudaStreamDestroy(cs); unload(); return false;
        }
        cursor += layer_bytes;

        auto upload_desc_vec = [&](const std::vector<strata::kernels::fitq::FitqDeviceExpertDesc>& v,
                                   const strata::kernels::fitq::FitqDeviceExpertDesc*& out_ptr) -> bool {
            void* dp = nullptr;
            const size_t nb = v.size() * sizeof(strata::kernels::fitq::FitqDeviceExpertDesc);
            if (!ck_cuda(cudaMalloc(&dp, nb), "malloc expert desc", err) ||
                !ck_cuda(cudaMemcpyAsync(dp, v.data(), nb, cudaMemcpyHostToDevice, cs), "copy expert desc", err)) {
                if (dp) cudaFree(dp);
                return false;
            }
            impl_->desc_allocs.push_back(dp);
            out_ptr = static_cast<const strata::kernels::fitq::FitqDeviceExpertDesc*>(dp);
            return true;
        };

        if (lp.fused) {
            if (!upload_desc_vec(h_gu_d, dev_l.d_gate_up)) { cudaStreamDestroy(cs); unload(); return false; }
        } else {
            if (!upload_desc_vec(h_g_d, dev_l.d_gate) || !upload_desc_vec(h_u_d, dev_l.d_up)) {
                cudaStreamDestroy(cs); unload(); return false;
            }
        }
        if (!upload_desc_vec(h_dn_d, dev_l.d_down)) { cudaStreamDestroy(cs); unload(); return false; }
    }

    if (!ck_cuda(cudaStreamSynchronize(cs), "sync FitqMoeStore load", err)) {
        cudaStreamDestroy(cs); unload(); return false;
    }
    cudaStreamDestroy(cs);
    impl_->total_bytes = cursor;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "strata: FITQ v%u native MoE loaded (%d layers x %lld experts, %.2f GiB VRAM in %.1f s)\n",
                 archive.version(), n_loc, static_cast<long long>(g.n_expert),
                 static_cast<double>(cursor) / 1073741824.0, secs);
    return true;
}

bool FitqMoeStore::forward_layer(
    int layer,
    const float* d_x_in,
    const int32_t* d_expert_ids,
    const float* d_expert_weights,
    float* d_y_out,
    uint32_t M,
    uint32_t top_k,
    bool accumulate,
    void* stream,
    std::string& err,
    const float* d_shared,
    const float* d_sg,
    void* bo_ready_event) const {
    if (!has_layer(layer)) {
        err = "FitqMoeStore::forward_layer: layer " + std::to_string(layer) + " not loaded";
        return false;
    }
    // Keep ws_decode pointers immutable for captured CUDA verify graphs; prefill (M > decode_max_m) uses ws_prefill.
    auto& ws = (M <= impl_->decode_max_m && impl_->decode_max_m > 0u) ? impl_->ws_decode : impl_->ws_prefill;
    return strata::kernels::fitq::fitq_moe_forward_f32(
        impl_->layers[static_cast<size_t>(layer - impl_->layer_lo)],
        ws, d_x_in, d_expert_ids, d_expert_weights, d_y_out, M, top_k, accumulate,
        static_cast<cudaStream_t>(stream), err, d_shared, d_sg,
        static_cast<cudaEvent_t>(bo_ready_event));
}

bool FitqMoeStore::init_gated_shared(
    const float* d_shared,
    const float* d_sg,
    float* d_bo,
    uint32_t M,
    uint32_t N,
    void* stream,
    std::string& err,
    bool accumulate) const {
    return strata::kernels::fitq::fitq_init_gated_shared_f32(
        d_shared, d_sg, d_bo, M, N, static_cast<cudaStream_t>(stream), err, accumulate);
}

bool FitqMoeStore::load_dense_prefill(
    const FitqArchive& archive,
    const ModelGeometry& g,
    const WeightTable& weights,
    uint64_t reserve_bytes,
    std::string& err,
    int layer_lo,
    int layer_hi) {
    if (!impl_ || !archive.is_open()) return true;
    if (const char* env = std::getenv("STRATA_FITQ_DENSE_PREFILL"); env != nullptr && env[0] == '0') {
        return true;
    }
    if (impl_->d_dense_arena != nullptr) return true;  // already loaded

    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        maj < 8) {
        return true;  // Ampere+ INT8 TC kernel only
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    // Keep at least 256 MiB (or caller reserve) + 32 MiB workspace headroom free so serve graphs never page.
    const uint64_t min_free = std::max<uint64_t>(reserve_bytes, 256ULL << 20) + (32ULL << 20);
    if (free_b <= min_free) return true;
    const uint64_t budget = static_cast<uint64_t>(free_b) - min_free;

    if (layer_lo < 0) layer_lo = 0;
    if (layer_hi <= 0 || layer_hi > g.n_layers) layer_hi = static_cast<int>(g.n_layers);

    const std::string& layers_pfx = archive.names().layers.empty()
                                        ? "model.language_model.layers."
                                        : archive.names().layers;
    const int hv = static_cast<int>(g.ssm_v_heads);
    const int hd = static_cast<int>(g.ssm_state_size);

    struct Cand {
        const void* key = nullptr;
        const FitqTensor* tensor = nullptr;
        GdnPerm perm = GdnPerm::None;
        uint64_t dev_bytes = 0;
        double score = 0.0;
    };
    std::vector<Cand> cands;

    auto consider = [&](const std::string& fname, const std::string& gname, GdnPerm perm) {
        const WeightRef* w = weights.find(gname);
        if (!w || !w->native_data) return;
        const FitqTensor* t = archive.find(fname);
        if (!t || (t->kind != FitqKind::Packed && t->kind != FitqKind::Plain8)) return;
        if (t->shape.size() != 2) return;
        const uint32_t N = static_cast<uint32_t>(t->shape[0]);
        const uint32_t K = static_cast<uint32_t>(t->shape[1]);
        if (N < 2048u || (N & 127u) != 0u || (K & 127u) != 0u) return;
        if (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) < 8000000ULL) return;
        if (t->rot_in != 128u || (t->rot_out != 1u && t->rot_out != 128u)) return;
        const uint32_t eff_blk = static_cast<uint32_t>(
            strata::quant::fitq::effective_a8_block_size(K, static_cast<uint32_t>(archive.a8_block_size())));
        if (eff_blk != 128u && eff_blk != K) return;
        if (perm != GdnPerm::None && (hd <= 0 || (hd & 127) != 0)) return;

        strata::kernels::fitq::FitqUploadMatrixDesc probe{};
        probe.code = (t->kind == FitqKind::Plain8) ? FitqCode::Plain8 : t->code;
        probe.N = N;
        probe.K = K;
        probe.rot_in = t->rot_in;
        probe.rot_out = t->rot_out;
        uint32_t dummy = 0;
        probe.h_sign_in = (t->rot_in > 1u) ? &dummy : nullptr;
        probe.h_sign_out = (t->rot_out > 1u) ? &dummy : nullptr;
        const uint64_t db = align_up_256(strata::kernels::fitq::fitq_matrix_device_bytes(probe));
        if (db == 0u) return;
        const double mult = (N >= K) ? 2.5 : ((t->kind == FitqKind::Plain8) ? 1.8 : 1.0);
        const double sc = mult * static_cast<double>(static_cast<uint64_t>(N) * K) / static_cast<double>(db);
        cands.push_back(Cand{w->native_data, t, perm, db, sc});
    };

    for (int L = layer_lo; L < layer_hi; ++L) {
        const std::string fp = layers_pfx + std::to_string(L) + ".";
        const std::string gp = "blk." + std::to_string(L) + ".";
        if (!is_qsa_layer(g, L)) {
            consider(fp + "linear_attn.in_proj_qkv.weight", gp + "attn_qkv.weight", GdnPerm::QkvVRows);
            consider(fp + "linear_attn.in_proj_z.weight", gp + "attn_gate.weight", GdnPerm::GateRows);
            consider(fp + "linear_attn.out_proj.weight", gp + "ssm_out.weight", GdnPerm::OutCols);
        } else {
            consider(fp + "self_attn.q_proj.weight", gp + "attn_q.weight", GdnPerm::None);
            consider(fp + "self_attn.o_proj.weight", gp + "attn_output.weight", GdnPerm::None);
        }
    }
    if (cands.empty()) return true;

    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.score > b.score;
    });

    std::vector<Cand> chosen;
    uint64_t arena_bytes = 0;
    for (const Cand& c : cands) {
        if (arena_bytes + c.dev_bytes <= budget) {
            chosen.push_back(c);
            arena_bytes += c.dev_bytes;
        }
    }
    if (chosen.empty()) return true;

    void* d_arena = nullptr;
    if (cudaMalloc(&d_arena, arena_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // best-effort optional accelerator; never fail startup
    }
    cudaStream_t cs = nullptr;
    if (!ck_cuda(cudaStreamCreate(&cs), "stream dense prefill", err)) {
        cudaFree(d_arena);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto* base = static_cast<uint8_t*>(d_arena);
    uint64_t cursor = 0;
    bool ok = true;
    for (const Cand& c : chosen) {
        const FitqTensor& t = *c.tensor;
        std::vector<uint8_t> w_raw, sr_raw, sin_raw, sout_raw;
        const auto& w_loc = (t.kind == FitqKind::Plain8) ? t.u8 : t.streams;
        if (!archive.read_part_bytes(w_loc, w_raw, err) ||
            !archive.read_part_bytes(t.s_row, sr_raw, err)) {
            ok = false; break;
        }
        if (t.rot_in > 1u) {
            const FitqTensor* st = archive.find(t.sign_in);
            if (!st || !archive.read_part_bytes(st->bits, sin_raw, err)) {
                err = "FITQ dense prefill: missing sign_in '" + t.sign_in + "'";
                ok = false; break;
            }
        }
        if (t.rot_out > 1u) {
            if (!archive.read_part_bytes(t.out_signs, sout_raw, err)) {
                ok = false; break;
            }
        }
        TileOrder order = t.tile_order;
        if (c.perm != GdnPerm::None) {
            permute_fitq_dense_gdn_host(t, w_raw, order, sr_raw, sin_raw, sout_raw, hv, hd, c.perm);
        }

        strata::kernels::fitq::FitqUploadMatrixDesc u{};
        u.code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
        u.src_order = order;
        u.N = static_cast<uint32_t>(t.shape[0]);
        u.K = static_cast<uint32_t>(t.shape[1]);
        u.rot_in = t.rot_in;
        u.rot_out = t.rot_out;
        u.a8_block_size = static_cast<uint32_t>(archive.a8_block_size());
        u.unit = t.unit;
        u.h_weights = w_raw.data();
        u.weight_bytes = w_raw.size();
        u.h_srow_fp32 = t.s_row_is_fp32 ? reinterpret_cast<const float*>(sr_raw.data()) : nullptr;
        u.h_srow_fp16 = t.s_row_is_fp32 ? nullptr : reinterpret_cast<const uint16_t*>(sr_raw.data());
        u.h_sign_in = sin_raw.empty() ? nullptr : reinterpret_cast<const uint32_t*>(sin_raw.data());
        u.h_sign_out = sout_raw.empty() ? nullptr : reinterpret_cast<const uint32_t*>(sout_raw.data());

        strata::kernels::fitq::FitqDeviceMatrix dmat{};
        if (!strata::kernels::fitq::fitq_upload_matrix(u, base + cursor, c.dev_bytes, dmat, cs, err)) {
            ok = false; break;
        }
        impl_->dense_prefill[c.key] = dmat;
        cursor += c.dev_bytes;
    }

    if (ok) ok = ck_cuda(cudaStreamSynchronize(cs), "sync dense prefill", err);
    cudaStreamDestroy(cs);
    if (!ok) {
        impl_->dense_prefill.clear();
        cudaFree(d_arena);
        return false;
    }

    impl_->d_dense_arena = d_arena;
    impl_->dense_bytes = arena_bytes;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "strata: FITQ native INT8 TC dense prefill cached %zu/%zu matrices (%.1f MiB VRAM in %.1f s)\n",
                 chosen.size(), cands.size(), static_cast<double>(arena_bytes) / 1048576.0, secs);
    return true;
}

bool FitqMoeStore::has_dense_prefill(const void* native_data) const noexcept {
    if (!impl_ || native_data == nullptr || impl_->dense_prefill.empty()) return false;
    return impl_->dense_prefill.find(native_data) != impl_->dense_prefill.end();
}

bool FitqMoeStore::dense_prefill_16_to_f32(
    const void* native_data,
    const uint16_t* d_x_in,
    float* d_y_out,
    uint32_t M,
    uint32_t ldx,
    uint32_t ldy,
    bool x_is_bf16,
    void* stream,
    std::string& err) const {
    if (!impl_) { err = "FitqMoeStore::dense_prefill_16_to_f32: not initialized"; return false; }
    const auto it = impl_->dense_prefill.find(native_data);
    if (it == impl_->dense_prefill.end()) {
        err = "FitqMoeStore::dense_prefill_16_to_f32: matrix not cached";
        return false;
    }
    return strata::kernels::fitq::fitq_linear_forward_f16_to_f32(
        it->second, impl_->ws_prefill, d_x_in, d_y_out, M, ldx, ldy, x_is_bf16, false,
        static_cast<cudaStream_t>(stream), err);
}

// ---- WeightTable::fitq_pool_bytes & load_fitq ----
bool WeightTable::fitq_pool_bytes(const FitqArchive& archive, const ModelGeometry& g, uint64_t& out,
                                  std::string& err, int layer_lo, int layer_hi) {
    (void) err;
    if (layer_lo < 0) layer_lo = 0;
    if (layer_hi <= 0 || layer_hi > g.n_layers) layer_hi = static_cast<int>(g.n_layers);

    const int64_t N = g.n_embd;
    const int64_t HC = g.hc;
    const int64_t HCLR = g.hc_lr;
    const int64_t HCN = HC * N;
    const int64_t NE = g.n_expert;
    const int64_t FF = g.n_ff_shexp;
    const int64_t C = g.ssm_conv_channels;
    const int64_t ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads;
    const int64_t Q_ROWS = g.n_head * 2 * g.head_dim;
    const int64_t KV_ROWS = g.n_head_kv * g.head_dim;
    const int64_t O_COLS = g.n_head * g.head_dim;
    const int64_t IDX_Q = g.idx_q_heads * g.idx_key_dim;
    const int64_t IDX_K = g.idx_key_dim;

    uint64_t pos = 0;
    auto add = [&](uint64_t b) { pos = align_up_256(pos) + b; };

    // Top-level HC mixer
    add(static_cast<uint64_t>(HCN) * 4ull);
    add(static_cast<uint64_t>(HCN) * static_cast<uint64_t>(HCLR) * 2ull);
    add(static_cast<uint64_t>(HCLR) * static_cast<uint64_t>(HCN) * 2ull);

    const bool use_hc_q8 = (HCN % 32 == 0 && HCLR % 32 == 0);
    for (int L = layer_lo; L < layer_hi; ++L) {
        add(static_cast<uint64_t>(HCN) * 4ull);
        add(static_cast<uint64_t>(HCN) * static_cast<uint64_t>(HC) * 2ull);
        add(use_hc_q8 ? q8_0_bytes(HCLR, HCN) : (static_cast<uint64_t>(HCLR) * static_cast<uint64_t>(HCN) * 2ull));
        add(use_hc_q8 ? q8_0_bytes(HCN, HCLR) : (static_cast<uint64_t>(HCN) * static_cast<uint64_t>(HCLR) * 2ull));
        add(static_cast<uint64_t>(HCN) * 4ull);
        add(static_cast<uint64_t>(HCN) * static_cast<uint64_t>(HC) * 2ull);
        add(use_hc_q8 ? q8_0_bytes(HCLR, HCN) : (static_cast<uint64_t>(HCLR) * static_cast<uint64_t>(HCN) * 2ull));
        add(use_hc_q8 ? q8_0_bytes(HCN, HCLR) : (static_cast<uint64_t>(HCN) * static_cast<uint64_t>(HCLR) * 2ull));
        add(static_cast<uint64_t>(N) * static_cast<uint64_t>(NE) * 2ull);
        add(static_cast<uint64_t>(N) * 2ull);
        add(q8_0_bytes(FF, N));
        add(q8_0_bytes(FF, N));
        add(q8_0_bytes(N, FF));

        if (!is_qsa_layer(g, L)) {
            add(static_cast<uint64_t>(HV) * 4ull);
            add(static_cast<uint64_t>(HV) * 4ull);
            add(static_cast<uint64_t>(g.ssm_state_size) * 4ull);
            add(static_cast<uint64_t>(C) * static_cast<uint64_t>(g.ssm_d_conv) * 4ull);
            add(static_cast<uint64_t>(HV) * static_cast<uint64_t>(N) * 2ull);
            add(static_cast<uint64_t>(HV) * static_cast<uint64_t>(N) * 2ull);
            add(q8_0_bytes(C, N));
            add(q8_0_bytes(ZV, N));
            add(q8_0_bytes(N, ZV));
        } else {
            add(static_cast<uint64_t>(g.head_dim) * 4ull);
            add(static_cast<uint64_t>(g.head_dim) * 4ull);
            add(static_cast<uint64_t>(g.idx_key_dim) * 4ull);
            add(static_cast<uint64_t>(g.idx_key_dim) * 4ull);
            add(q8_0_bytes(KV_ROWS, N));
            add(q8_0_bytes(KV_ROWS, N));
            add(static_cast<uint64_t>(IDX_Q) * static_cast<uint64_t>(N) * 2ull);
            add(static_cast<uint64_t>(IDX_K) * static_cast<uint64_t>(N) * 2ull);
            add(q8_0_bytes(Q_ROWS, N));
            add(q8_0_bytes(N, O_COLS));
        }
    }

    const std::string& lpfx = archive.names().layers.empty() ? "model.language_model.layers." : archive.names().layers;
    if (archive.has(lpfx + "1.ple.conv1d.weight")) {
        add(static_cast<uint64_t>(HCN) * 4ull * 2ull);
        add(static_cast<uint64_t>(HCN) * 4ull);
        add(static_cast<uint64_t>(HCN) * 4ull);
        add(static_cast<uint64_t>(HCN) * 4ull);
        add(static_cast<uint64_t>(HCN) * static_cast<uint64_t>(N) * 2ull);
        add(static_cast<uint64_t>(N) * static_cast<uint64_t>(N) * 2ull);
    }

    // Reserve shared Q8_1 scratch for native projections
    add(static_cast<uint64_t>(strata::kernels::native_q8_1_bytes(static_cast<int>(std::max(O_COLS, HCN)), 1)));
    out = align_up_256(pos);
    return true;
}

bool WeightTable::load_fitq(const FitqArchive& archive, const ModelGeometry& g, void* arena_base,
                            uint64_t arena_bytes, std::string& err, int layer_lo, int layer_hi) {
    if (layer_lo < 0) layer_lo = 0;
    if (layer_hi <= 0 || layer_hi > g.n_layers) layer_hi = static_cast<int>(g.n_layers);

    uint64_t need = 0;
    if (!fitq_pool_bytes(archive, g, need, err, layer_lo, layer_hi)) return false;
    if (arena_base == nullptr || arena_bytes < need) {
        err = "WeightTable::load_fitq: arena too small";
        return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    table_.clear();
    report_ = LoadReport{};

    const int64_t N = g.n_embd;
    const int64_t HC = g.hc;
    const int64_t HCLR = g.hc_lr;
    const int64_t HCN = HC * N;
    const int64_t NE = g.n_expert;
    const int64_t FF = g.n_ff_shexp;
    const int64_t C = g.ssm_conv_channels;
    const int64_t ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads;
    const int64_t HD = g.ssm_state_size;
    const int64_t Q_ROWS = g.n_head * 2 * g.head_dim;
    const int64_t KV_ROWS = g.n_head_kv * g.head_dim;
    const int64_t O_COLS = g.n_head * g.head_dim;
    const int64_t IDX_Q = g.idx_q_heads * g.idx_key_dim;
    const int64_t IDX_K = g.idx_key_dim;

    auto* base = static_cast<uint8_t*>(arena_base);
    uint64_t pos = 0;
    auto alloc = [&](uint64_t b) -> uint8_t* {
        pos = align_up_256(pos);
        uint8_t* p = base + pos;
        pos += b;
        return p;
    };

    const size_t scratch_elems = static_cast<size_t>(std::max({Q_ROWS * N, C * N, HCN * HCLR, HCN * N}));
    float* d_f32_tmp = nullptr;
    cudaStream_t cs = nullptr;
    if (!ck_cuda(cudaMalloc(&d_f32_tmp, scratch_elems * sizeof(float)), "malloc f32 tmp", err) ||
        !ck_cuda(cudaStreamCreate(&cs), "stream load_fitq", err)) {
        if (d_f32_tmp) cudaFree(d_f32_tmp);
        return false;
    }
    auto cleanup = [&]() {
        cudaFree(d_f32_tmp);
        cudaStreamDestroy(cs);
    };

    void* d_shared_q8_1 = alloc(static_cast<uint64_t>(
        strata::kernels::native_q8_1_bytes(static_cast<int>(std::max(O_COLS, HCN)), 1)));

    auto put_f32 = [&](const std::string& gname, int64_t ne0, int64_t ne1, const std::vector<float>& vals) -> bool {
        const uint64_t nb = static_cast<uint64_t>(vals.size()) * 4ull;
        uint8_t* dp = alloc(nb);
        if (!ck_cuda(cudaMemcpyAsync(dp, vals.data(), nb, cudaMemcpyHostToDevice, cs), gname.c_str(), err) ||
            !ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        WeightRef r{};
        r.data = dp; r.bytes = nb; r.ne0 = ne0; r.ne1 = ne1; r.elements = static_cast<int64_t>(vals.size());
        r.kind = WeightKind::F32; r.resident = true;
        table_[gname] = r;
        return true;
    };

    auto put_f16_host = [&](const std::string& gname, int64_t ne0, int64_t ne1, const std::vector<uint16_t>& vals) -> bool {
        const uint64_t nb = static_cast<uint64_t>(vals.size()) * 2ull;
        uint8_t* dp = alloc(nb);
        if (!ck_cuda(cudaMemcpyAsync(dp, vals.data(), nb, cudaMemcpyHostToDevice, cs), gname.c_str(), err) ||
            !ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        WeightRef r{};
        r.data = dp; r.bytes = nb; r.ne0 = ne0; r.ne1 = ne1; r.elements = static_cast<int64_t>(vals.size());
        r.kind = WeightKind::F16InF32; r.resident = true;
        table_[gname] = r;
        return true;
    };

    auto put_bf16_host = [&](const std::string& gname, int64_t ne0, int64_t ne1, const std::vector<uint16_t>& vals) -> bool {
        const uint64_t nb = static_cast<uint64_t>(vals.size()) * 2ull;
        uint8_t* dp = alloc(nb);
        if (!ck_cuda(cudaMemcpyAsync(dp, vals.data(), nb, cudaMemcpyHostToDevice, cs), gname.c_str(), err) ||
            !ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        WeightRef r{};
        r.data = dp; r.bytes = nb; r.ne0 = ne0; r.ne1 = ne1; r.elements = static_cast<int64_t>(vals.size());
        r.kind = WeightKind::Bf16InF32; r.resident = true;
        table_[gname] = r;
        return true;
    };

    auto load_norm_f32 = [&](const std::string& fname, const std::string& gname, int64_t n_el, bool add_one) -> bool {
        std::vector<float> v;
        if (!read_exact_as_f32(archive, fname, static_cast<size_t>(n_el), v, err)) return false;
        if (add_one) for (float& x : v) x += 1.0f;
        return put_f32(gname, n_el, 0, v);
    };

    auto load_exact_bf16 = [&](const std::string& fname, const std::string& gname, int64_t ne0, int64_t ne1) -> bool {
        const size_t n_el = static_cast<size_t>(ne0) * static_cast<size_t>(ne1 > 0 ? ne1 : 1);
        std::vector<uint16_t> v;
        if (!read_exact_as_bf16(archive, fname, n_el, v, err)) return false;
        return put_bf16_host(gname, ne0, ne1, v);
    };

    auto load_decoded_bf16 = [&](const std::string& fname, const std::string& gname, int64_t ne0, int64_t ne1) -> bool {
        const FitqTensor* t = archive.find(fname);
        if (!t) { err = "FITQ: missing tensor '" + fname + "'"; return false; }
        if (!decode_fitq_matrix_to_gpu_f32(archive, *t, d_f32_tmp, cs, err)) return false;
        const size_t n_el = static_cast<size_t>(ne1) * static_cast<size_t>(ne0);
        std::vector<float> hf(n_el);
        if (!ck_cuda(cudaMemcpyAsync(hf.data(), d_f32_tmp, n_el * 4u, cudaMemcpyDeviceToHost, cs), gname.c_str(), err) ||
            !ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        std::vector<uint16_t> hb(n_el);
        for (size_t i = 0; i < n_el; ++i) hb[i] = f32_to_bf16_rne(hf[i]);
        return put_bf16_host(gname, ne0, ne1, hb);
    };

    size_t q8_inplace_packed = 0;
    uint64_t q8_inplace_bytes = 0;
    auto load_decoded_q8 = [&](const std::string& fname, const std::string& gname, int64_t ne0, int64_t ne1,
                               GdnPerm perm, bool is_hc) -> bool {
        const FitqTensor* t = archive.find(fname);
        if (!t) { err = "FITQ: missing tensor '" + fname + "'"; return false; }
        const uint64_t nb = q8_0_bytes(ne1, ne0);
        uint8_t* dp = alloc(nb);
        const bool do_inplace =
            !is_hc && gname != "blk.1.ple_key.weight" &&
            strata::kernels::native_q8_0_inplace_enabled() &&
            strata::kernels::native_q8_0_inplace_eligible(static_cast<int>(ne0), static_cast<int>(ne1));

        if (perm == GdnPerm::None && t->kind != FitqKind::Exact) {
            strata::kernels::fitq::FitqUploadMatrixDesc probe{};
            probe.code = (t->kind == FitqKind::Plain8) ? FitqCode::Plain8 : t->code;
            probe.N = static_cast<uint32_t>(ne1);
            probe.K = static_cast<uint32_t>(ne0);
            probe.rot_in = t->rot_in;
            probe.rot_out = t->rot_out;
            uint32_t dummy = 0;
            probe.h_sign_in = (t->rot_in > 1u) ? &dummy : nullptr;
            probe.h_sign_out = (t->rot_out > 1u) ? &dummy : nullptr;
            const size_t tb = strata::kernels::fitq::fitq_matrix_device_bytes(probe);
            void* d_tmp = nullptr;
            if (!ck_cuda(cudaMalloc(&d_tmp, tb), "malloc tmp q8", err)) return false;
            strata::kernels::fitq::FitqDeviceMatrix dmat{};
            bool ok = upload_fitq_tensor_to_device(archive, *t, nullptr, d_tmp, tb, dmat, cs, err);
            if (ok) ok = strata::kernels::fitq::fitq_dequant_matrix_q8_0(dmat, dp, d_f32_tmp, cs, err);
            if (ok) ok = ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err);
            cudaFree(d_tmp);
            if (!ok) return false;
            if (do_inplace) {
                std::vector<uint8_t> raw_q8(nb), packed_q8(nb);
                if (!ck_cuda(cudaMemcpy(raw_q8.data(), dp, nb, cudaMemcpyDeviceToHost), gname.c_str(), err)) return false;
                strata::kernels::native_q8_0_pack_host(raw_q8.data(), packed_q8.data(), static_cast<int>(ne0), static_cast<int>(ne1));
                if (!ck_cuda(cudaMemcpy(dp, packed_q8.data(), nb, cudaMemcpyHostToDevice), gname.c_str(), err)) return false;
                strata::kernels::native_q8_0_packed_register(dp, dp, static_cast<int>(ne0), static_cast<int>(ne1));
                ++q8_inplace_packed;
                q8_inplace_bytes += nb;
            }
        } else {
            if (!decode_fitq_matrix_to_gpu_f32(archive, *t, d_f32_tmp, cs, err)) return false;
            std::vector<float> hf(static_cast<size_t>(ne1 * ne0));
            if (!ck_cuda(cudaMemcpyAsync(hf.data(), d_f32_tmp, hf.size() * 4u, cudaMemcpyDeviceToHost, cs), gname.c_str(), err) ||
                !ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
            apply_gdn_perm_host(hf, ne1, ne0, static_cast<int>(HV), static_cast<int>(HD), perm);
            std::vector<uint8_t> hq(nb);
            quantize_rows_f32_to_q8_0(hf.data(), hq.data(), ne1, ne0);
            if (do_inplace) {
                std::vector<uint8_t> packed_q8(nb);
                strata::kernels::native_q8_0_pack_host(hq.data(), packed_q8.data(), static_cast<int>(ne0), static_cast<int>(ne1));
                if (!ck_cuda(cudaMemcpyAsync(dp, packed_q8.data(), nb, cudaMemcpyHostToDevice, cs), gname.c_str(), err) ||
                    !ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
                strata::kernels::native_q8_0_packed_register(dp, dp, static_cast<int>(ne0), static_cast<int>(ne1));
                ++q8_inplace_packed;
                q8_inplace_bytes += nb;
            } else {
                if (!ck_cuda(cudaMemcpyAsync(dp, hq.data(), nb, cudaMemcpyHostToDevice, cs), gname.c_str(), err) ||
                    !ck_cuda(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
            }
        }

        WeightRef r{};
        r.ne0 = ne0; r.ne1 = ne1; r.elements = ne0 * ne1;
        if (is_hc) {
            r.kind = WeightKind::Bf16InF32;
            r.hc_q8 = dp;
            r.bytes = nb;
            r.resident = false;
        } else {
            r.kind = WeightKind::Verbatim;
            r.code_bits = 8;
            r.group_elems = 32;
            r.native_data = dp;
            r.native_q8_1 = d_shared_q8_1;
            r.native_type = 8;  // Q8_0
            r.native_bytes = nb;
            r.resident = false;
        }
        table_[gname] = r;
        return true;
    };

    // Metadata-only entries for output.weight (NativeHead) and token_embd.weight (NativeEmbed)
    {
        WeightRef r{};
        r.ne0 = N; r.ne1 = g.n_vocab; r.elements = N * g.n_vocab;
        r.kind = WeightKind::Verbatim; r.code_bits = 8; r.group_elems = 32; r.resident = false;
        table_["output.weight"] = r;
        table_["token_embd.weight"] = r;
    }

    const std::string& layers_pfx = archive.names().layers.empty() ? "model.language_model.layers." : archive.names().layers;
    std::string model_pfx = layers_pfx;
    const size_t lpos = model_pfx.rfind("layers.");
    if (lpos != std::string::npos) model_pfx.resize(lpos);

    // Top-level hyper_connection_mixer
    if (!load_norm_f32(model_pfx + "hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight", HCN, true) ||
        !load_exact_bf16(model_pfx + "hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_down.weight", HCN, HCLR) ||
        !load_exact_bf16(model_pfx + "hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight", HCLR, HCN)) {
        cleanup();
        return false;
    }

    const bool use_hc_q8 = (HCN % 32 == 0 && HCLR % 32 == 0);
    auto load_hc_mat = [&](const std::string& fn, const std::string& gn, int64_t ne0, int64_t ne1) -> bool {
        return use_hc_q8 ? load_decoded_q8(fn, gn, ne0, ne1, GdnPerm::None, true)
                         : load_decoded_bf16(fn, gn, ne0, ne1);
    };

    for (int L = layer_lo; L < layer_hi; ++L) {
        const std::string fp = layers_pfx + std::to_string(L) + ".";
        const std::string gp = "blk." + std::to_string(L) + ".";

        if (!load_norm_f32(fp + "attn_hyper_connection.hc_norm.weight", gp + "hc_attn_norm.weight", HCN, true) ||
            !load_exact_bf16(fp + "attn_hyper_connection.block_inject_weight.weight", gp + "hc_attn_inject.weight", HCN, HC) ||
            !load_hc_mat(fp + "attn_hyper_connection.input_mix_weight_down.weight", gp + "hc_attn_down.weight", HCN, HCLR) ||
            !load_hc_mat(fp + "attn_hyper_connection.input_mix_weight_up.weight", gp + "hc_attn_up.weight", HCLR, HCN) ||
            !load_norm_f32(fp + "mlp_hyper_connection.hc_norm.weight", gp + "hc_ffn_norm.weight", HCN, true) ||
            !load_exact_bf16(fp + "mlp_hyper_connection.block_inject_weight.weight", gp + "hc_ffn_inject.weight", HCN, HC) ||
            !load_hc_mat(fp + "mlp_hyper_connection.input_mix_weight_down.weight", gp + "hc_ffn_down.weight", HCN, HCLR) ||
            !load_hc_mat(fp + "mlp_hyper_connection.input_mix_weight_up.weight", gp + "hc_ffn_up.weight", HCLR, HCN) ||
            !load_exact_bf16(fp + "mlp.gate.weight", gp + "ffn_gate_inp.weight", N, NE) ||
            !load_exact_bf16(fp + "mlp.shared_expert_gate.weight", gp + "ffn_gate_inp_shexp.weight", N, 0) ||
            !load_decoded_q8(fp + "mlp.shared_expert.gate_proj.weight", gp + "ffn_gate_shexp.weight", N, FF, GdnPerm::None, false) ||
            !load_decoded_q8(fp + "mlp.shared_expert.up_proj.weight", gp + "ffn_up_shexp.weight", N, FF, GdnPerm::None, false) ||
            !load_decoded_q8(fp + "mlp.shared_expert.down_proj.weight", gp + "ffn_down_shexp.weight", FF, N, GdnPerm::None, false)) {
            cleanup();
            return false;
        }

        if (!is_qsa_layer(g, L)) {
            std::vector<float> alog, ssm_a(static_cast<size_t>(HV)), dtb, dtb_p(static_cast<size_t>(HV));
            std::vector<float> conv, conv_p(static_cast<size_t>(C * g.ssm_d_conv));
            if (!read_exact_as_f32(archive, fp + "linear_attn.A_log", static_cast<size_t>(HV), alog, err) ||
                !read_exact_as_f32(archive, fp + "linear_attn.dt_bias", static_cast<size_t>(HV), dtb, err) ||
                !read_exact_as_f32(archive, fp + "linear_attn.conv1d.weight", static_cast<size_t>(C * g.ssm_d_conv), conv, err)) {
                cleanup(); return false;
            }
            for (int j = 0; j < HV; ++j) {
                const int pj = gdn_head_perm(j, static_cast<int>(HV));
                ssm_a[static_cast<size_t>(j)] = -std::exp(alog[static_cast<size_t>(pj)]);
                dtb_p[static_cast<size_t>(j)] = dtb[static_cast<size_t>(pj)];
            }
            const int64_t v_off = C - HV * HD;
            std::memcpy(conv_p.data(), conv.data(), static_cast<size_t>(v_off * g.ssm_d_conv) * sizeof(float));
            for (int j = 0; j < HV; ++j) {
                const int pj = gdn_head_perm(j, static_cast<int>(HV));
                std::memcpy(conv_p.data() + (v_off + static_cast<int64_t>(j) * HD) * g.ssm_d_conv,
                            conv.data() + (v_off + static_cast<int64_t>(pj) * HD) * g.ssm_d_conv,
                            static_cast<size_t>(HD * g.ssm_d_conv) * sizeof(float));
            }
            std::vector<uint16_t> a_in, a_p(static_cast<size_t>(HV * N)), b_in, b_p(static_cast<size_t>(HV * N));
            if (!read_exact_as_bf16(archive, fp + "linear_attn.in_proj_a.weight", static_cast<size_t>(HV * N), a_in, err) ||
                !read_exact_as_bf16(archive, fp + "linear_attn.in_proj_b.weight", static_cast<size_t>(HV * N), b_in, err)) {
                cleanup(); return false;
            }
            for (int j = 0; j < HV; ++j) {
                const int pj = gdn_head_perm(j, static_cast<int>(HV));
                std::memcpy(a_p.data() + static_cast<size_t>(j) * N, a_in.data() + static_cast<size_t>(pj) * N, static_cast<size_t>(N) * 2u);
                std::memcpy(b_p.data() + static_cast<size_t>(j) * N, b_in.data() + static_cast<size_t>(pj) * N, static_cast<size_t>(N) * 2u);
            }
            if (!put_f32(gp + "ssm_a", HV, 0, ssm_a) ||
                !put_f32(gp + "ssm_dt.bias", HV, 0, dtb_p) ||
                !load_norm_f32(fp + "linear_attn.norm.weight", gp + "ssm_norm.weight", HD, false) ||
                !put_f32(gp + "ssm_conv1d.weight", g.ssm_d_conv, C, conv_p) ||
                !put_bf16_host(gp + "ssm_alpha.weight", N, HV, a_p) ||
                !put_bf16_host(gp + "ssm_beta.weight", N, HV, b_p) ||
                !load_decoded_q8(fp + "linear_attn.in_proj_qkv.weight", gp + "attn_qkv.weight", N, C, GdnPerm::QkvVRows, false) ||
                !load_decoded_q8(fp + "linear_attn.in_proj_z.weight", gp + "attn_gate.weight", N, ZV, GdnPerm::GateRows, false) ||
                !load_decoded_q8(fp + "linear_attn.out_proj.weight", gp + "ssm_out.weight", ZV, N, GdnPerm::OutCols, false)) {
                cleanup(); return false;
            }
        } else {
            std::vector<uint16_t> idx_qk;
            if (!read_exact_as_bf16(archive, fp + "self_attn.indexer.index_qk_proj.weight",
                                    static_cast<size_t>((IDX_Q + IDX_K) * N), idx_qk, err)) {
                cleanup(); return false;
            }
            std::vector<uint16_t> idx_q(idx_qk.begin(), idx_qk.begin() + IDX_Q * N);
            std::vector<uint16_t> idx_k(idx_qk.begin() + IDX_Q * N, idx_qk.end());

            if (!load_norm_f32(fp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", g.head_dim, true) ||
                !load_norm_f32(fp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", g.head_dim, true) ||
                !load_norm_f32(fp + "self_attn.indexer.q_layernorm.weight", gp + "indexer.q_norm.weight", g.idx_key_dim, true) ||
                !load_norm_f32(fp + "self_attn.indexer.k_layernorm.weight", gp + "indexer.k_norm.weight", g.idx_key_dim, true) ||
                !load_decoded_q8(fp + "self_attn.k_proj.weight", gp + "attn_k.weight", N, KV_ROWS, GdnPerm::None, false) ||
                !load_decoded_q8(fp + "self_attn.v_proj.weight", gp + "attn_v.weight", N, KV_ROWS, GdnPerm::None, false) ||
                !put_bf16_host(gp + "indexer.q_proj.weight", N, IDX_Q, idx_q) ||
                !put_bf16_host(gp + "indexer.k_proj.weight", N, IDX_K, idx_k) ||
                !load_decoded_q8(fp + "self_attn.q_proj.weight", gp + "attn_q.weight", N, Q_ROWS, GdnPerm::None, false) ||
                !load_decoded_q8(fp + "self_attn.o_proj.weight", gp + "attn_output.weight", O_COLS, N, GdnPerm::None, false)) {
                cleanup(); return false;
            }
        }
    }

    if (archive.has(layers_pfx + "1.ple.conv1d.weight")) {
        std::vector<float> pconv_f;
        if (!read_exact_as_f32(archive, layers_pfx + "1.ple.conv1d.weight", static_cast<size_t>(HCN * 4), pconv_f, err)) {
            cleanup(); return false;
        }
        std::vector<uint16_t> pconv_f16(pconv_f.size());
        for (size_t i = 0; i < pconv_f.size(); ++i) pconv_f16[i] = f32_to_f16(pconv_f[i]);
        if (!put_f16_host("blk.1.ple_conv1d.weight", 4, HCN, pconv_f16) ||
            !load_norm_f32(layers_pfx + "1.ple.norm_conv.weight", "blk.1.ple_norm_conv.weight", HCN, true) ||
            !load_norm_f32(layers_pfx + "1.ple.norm_key.weight", "blk.1.ple_norm_key.weight", HCN, true) ||
            !load_norm_f32(layers_pfx + "1.ple.norm_query.weight", "blk.1.ple_norm_query.weight", HCN, true) ||
            !load_decoded_bf16(layers_pfx + "1.ple.key_proj.weight", "blk.1.ple_key.weight", N, HCN) ||
            !load_decoded_bf16(layers_pfx + "1.ple.value_proj.weight", "blk.1.ple_value.weight", N, N)) {
            cleanup(); return false;
        }
    }

    cleanup();
    if (q8_inplace_packed > 0) {
        std::fprintf(stderr, "strata: FITQ dense Q8_0 packed in-place (%zu matrices, %.1f MiB, +0.0 MiB VRAM)\n",
                     q8_inplace_packed, static_cast<double>(q8_inplace_bytes) / 1048576.0);
    }
    if (use_hc_q8 && !NativeDense::prepare_fitq_hc_q8(*this, err)) {
        return false;
    }
    report_.tensors = table_.size();
    report_.arena_bytes = align_up_256(pos);
    report_.upload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return true;
}

// ---- NativeHead::load_fitq ----
bool NativeHead::load_fitq(const FitqArchive& archive, int64_t n_in, int64_t n_out, std::string& err) {
    unload();
    const std::string& hname = archive.names().head.empty() ? "lm_head.weight" : archive.names().head;
    const FitqTensor* t = archive.find(hname);
    if (!t || t->shape.size() != 2 || t->shape[0] != n_out || t->shape[1] != n_in) {
        err = "NativeHead::load_fitq: '" + hname + "' missing or shape mismatch";
        return false;
    }

    const uint64_t bytes = q8_0_bytes(n_out, n_in);
    void* weights = nullptr;
    void* scratch = nullptr;
    cudaStream_t cs = nullptr;
    if (!ck_cuda(cudaMalloc(&weights, bytes), "malloc lm_head Q8_0", err) ||
        !ck_cuda(cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes(static_cast<int>(n_in), 1)), "malloc lm_head scratch", err) ||
        !ck_cuda(cudaStreamCreate(&cs), "stream lm_head", err)) {
        if (weights) cudaFree(weights);
        if (scratch) cudaFree(scratch);
        if (cs) cudaStreamDestroy(cs);
        return false;
    }

    // Decode in bounded row chunks to avoid huge FP32 scratch on large vocabularies
    const bool simple_plain8_unrot = (t->kind == FitqKind::Plain8 && t->rot_in == 1u && t->rot_out == 1u);
    bool ok = true;
    if (simple_plain8_unrot) {
        std::vector<uint8_t> u8_raw, sr_raw;
        ok = archive.read_part_bytes(t->u8, u8_raw, err) && archive.read_part_bytes(t->s_row, sr_raw, err);
        if (ok) {
            std::vector<uint8_t> h_q8(bytes);
            std::vector<float> row_f(static_cast<size_t>(n_in));
            const float* sr_f32 = t->s_row_is_fp32 ? reinterpret_cast<const float*>(sr_raw.data()) : nullptr;
            const uint16_t* sr_f16 = t->s_row_is_fp32 ? nullptr : reinterpret_cast<const uint16_t*>(sr_raw.data());
            for (int64_t r = 0; r < n_out; ++r) {
                const float sr = sr_f32 ? sr_f32[r] : f16_to_f32(sr_f16[r]);
                const uint8_t* src = u8_raw.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in);
                for (int64_t c = 0; c < n_in; ++c) row_f[static_cast<size_t>(c)] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
                quantize_rows_f32_to_q8_0(row_f.data(), h_q8.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in / 32) * 34u, 1, n_in);
            }
            ok = ck_cuda(cudaMemcpyAsync(weights, h_q8.data(), bytes, cudaMemcpyHostToDevice, cs), "upload lm_head", err) &&
                 ck_cuda(cudaStreamSynchronize(cs), "sync lm_head", err);
        }
    } else {
        // Upload once, then dequantize to Q8_0 in bounded 16384-row chunks when rot_out == 1
        // (keeps peak scratch <= 128 MiB even for 250K-vocab heads).
        strata::kernels::fitq::FitqUploadMatrixDesc probe{};
        probe.code = (t->kind == FitqKind::Plain8) ? FitqCode::Plain8 : t->code;
        probe.N = static_cast<uint32_t>(n_out);
        probe.K = static_cast<uint32_t>(n_in);
        probe.rot_in = t->rot_in;
        probe.rot_out = t->rot_out;
        uint32_t dummy = 0;
        probe.h_sign_in = (t->rot_in > 1u) ? &dummy : nullptr;
        probe.h_sign_out = (t->rot_out > 1u) ? &dummy : nullptr;
        const size_t tb = strata::kernels::fitq::fitq_matrix_device_bytes(probe);
        void* d_tmp = nullptr;
        const int64_t chunk_rows = (t->rot_out == 1u) ? std::min<int64_t>(n_out, 16384) : n_out;
        float* d_f32 = nullptr;
        if (!ck_cuda(cudaMalloc(&d_tmp, tb), "malloc lm_head tmp", err) ||
            !ck_cuda(cudaMalloc(&d_f32, static_cast<size_t>(chunk_rows * n_in) * sizeof(float)), "malloc lm_head f32", err)) {
            if (d_tmp) cudaFree(d_tmp);
            if (d_f32) cudaFree(d_f32);
            ok = false;
        } else {
            strata::kernels::fitq::FitqDeviceMatrix dmat{};
            ok = upload_fitq_tensor_to_device(archive, *t, nullptr, d_tmp, tb, dmat, cs, err);
            const auto* spec = strata::quant::fitq::code_spec(dmat.code);
            const bool is_plain8 = (dmat.code == FitqCode::Plain8);
            const size_t q8_row_b = static_cast<size_t>(n_in / 32) * 34u;
            for (int64_t r0 = 0; ok && r0 < n_out; r0 += chunk_rows) {
                const int64_t rc = std::min<int64_t>(chunk_rows, n_out - r0);
                strata::kernels::fitq::FitqDeviceMatrix sub = dmat;
                sub.N = static_cast<uint32_t>(rc);
                sub.d_srow = dmat.d_srow + r0;
                if (is_plain8) {
                    sub.d_weights = static_cast<const uint8_t*>(dmat.d_weights) + static_cast<size_t>(r0 * n_in);
                } else {
                    const size_t tile_stride = static_cast<size_t>(n_in / 16) * static_cast<size_t>(spec->W) * 4u;
                    sub.d_weights = static_cast<const uint8_t*>(dmat.d_weights) + static_cast<size_t>(r0 / 16) * tile_stride;
                }
                void* dst_q8 = static_cast<uint8_t*>(weights) + static_cast<size_t>(r0) * q8_row_b;
                ok = strata::kernels::fitq::fitq_dequant_matrix_q8_0(sub, dst_q8, d_f32, cs, err);
            }
            if (ok) ok = ck_cuda(cudaStreamSynchronize(cs), "sync lm_head deq", err);
            cudaFree(d_tmp);
            cudaFree(d_f32);
        }
    }
    cudaStreamDestroy(cs);
    if (!ok) {
        cudaFree(weights);
        cudaFree(scratch);
        return false;
    }

    weights_ = weights;
    host_ = nullptr;
    scratch_ = scratch;
    bytes_ = bytes;
    n_in_ = static_cast<int>(n_in);
    n_out_ = static_cast<int>(n_out);
    type_ = 8;  // Q8_0
    { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }

    if (strata::kernels::vhead_bitplane_enabled()) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (1536ull << 20)) {
            bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
            if (bitplane_ != nullptr) {
                ++bitplane_gen_;
                std::fprintf(stderr, "strata: FITQ exact bit-plane LM head enabled (Q8_0)\n");
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    return true;
}

// ---- NativeEmbed::load_fitq ----
bool NativeEmbed::load_fitq(const FitqArchive& archive, int64_t n_embd, int64_t n_vocab, std::string& err) {
    const std::string& ename = archive.names().embedding.empty() ? "model.language_model.embed_tokens.weight" : archive.names().embedding;
    const FitqTensor* t = archive.find(ename);
    if (!t || t->shape.size() != 2 || t->shape[0] != n_vocab || t->shape[1] != n_embd) {
        err = "NativeEmbed::load_fitq: '" + ename + "' missing or shape mismatch";
        return false;
    }
    const size_t row = static_cast<size_t>(n_embd / 32) * 34u;
    const uint64_t bytes = static_cast<uint64_t>(row) * static_cast<uint64_t>(n_vocab);

    void* hp = nullptr;
    void* dp = nullptr;
    if (!ck_cuda(cudaHostAlloc(&hp, bytes, cudaHostAllocMapped), "cudaHostAlloc embed", err) ||
        !ck_cuda(cudaHostGetDevicePointer(&dp, hp, 0), "cudaHostGetDevicePointer embed", err)) {
        if (hp) cudaFreeHost(hp);
        return false;
    }

    auto* dst = static_cast<uint8_t*>(hp);
    if (t->kind == FitqKind::Int8Row) {
        std::vector<uint8_t> u8_raw, sc_raw;
        if (!archive.read_part_bytes(t->u8, u8_raw, err) || !archive.read_part_bytes(t->scale, sc_raw, err)) {
            cudaFreeHost(hp);
            return false;
        }
        const auto* scales = reinterpret_cast<const uint16_t*>(sc_raw.data());
        std::vector<float> row_f(static_cast<size_t>(n_embd));
        for (int64_t r = 0; r < n_vocab; ++r) {
            strata::quant::fitq::decode_int8row_f32(
                u8_raw.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd),
                scales[r], static_cast<size_t>(n_embd), row_f.data());
            quantize_rows_f32_to_q8_0(row_f.data(), dst + static_cast<size_t>(r) * row, 1, n_embd);
        }
    } else {
        std::vector<float> all_f;
        if (!archive.decode_tensor_f32(ename, all_f, err)) {
            cudaFreeHost(hp);
            return false;
        }
        quantize_rows_f32_to_q8_0(all_f.data(), dst, n_vocab, n_embd);
    }

    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));
    host_ = hp;
    dev_ = dp;
    bytes_ = bytes;
    row_ = row;
    n_embd_ = n_embd;
    n_vocab_ = n_vocab;
    type_ = 8;  // Q8_0
    return true;
}

#else  // !STRATA_FITQ_HAVE_CUDA

struct FitqMoeStore::Impl {};
FitqMoeStore::FitqMoeStore() = default;
FitqMoeStore::~FitqMoeStore() = default;
void FitqMoeStore::unload() noexcept {}
bool FitqMoeStore::loaded() const noexcept { return false; }
bool FitqMoeStore::has_layer(int) const noexcept { return false; }
uint64_t FitqMoeStore::weight_bytes() const noexcept { return 0; }
bool FitqMoeStore::prepare_workspace(uint32_t, uint32_t, std::string&) const { return false; }
bool FitqMoeStore::load(const FitqArchive&, const ModelGeometry&, int, int, std::string& err) {
    err = "FITQ execution requires CUDA build";
    return false;
}
bool FitqMoeStore::forward_layer(int, const float*, const int32_t*, const float*, float*, uint32_t, uint32_t, bool, void*, std::string& err, const float*, const float*, void*) const {
    err = "FITQ execution requires CUDA build";
    return false;
}
bool FitqMoeStore::init_gated_shared(const float*, const float*, float*, uint32_t, uint32_t, void*, std::string& err, bool) const {
    err = "FITQ execution requires CUDA build";
    return false;
}
bool FitqMoeStore::load_dense_prefill(const FitqArchive&, const ModelGeometry&, const WeightTable&, uint64_t, std::string&, int, int) {
    return true;
}
bool FitqMoeStore::has_dense_prefill(const void*) const noexcept { return false; }
bool FitqMoeStore::dense_prefill_16_to_f32(const void*, const uint16_t*, float*, uint32_t, uint32_t, uint32_t, bool, void*, std::string& err) const {
    err = "FITQ execution requires CUDA build";
    return false;
}

bool WeightTable::fitq_pool_bytes(const FitqArchive&, const ModelGeometry&, uint64_t&, std::string& err, int, int) {
    err = "FITQ execution requires CUDA build";
    return false;
}
bool WeightTable::load_fitq(const FitqArchive&, const ModelGeometry&, void*, uint64_t, std::string& err, int, int) {
    err = "FITQ execution requires CUDA build";
    return false;
}
bool NativeHead::load_fitq(const FitqArchive&, int64_t, int64_t, std::string& err) {
    err = "FITQ execution requires CUDA build";
    return false;
}
bool NativeEmbed::load_fitq(const FitqArchive&, int64_t, int64_t, std::string& err) {
    err = "FITQ execution requires CUDA build";
    return false;
}

#endif  // STRATA_FITQ_HAVE_CUDA

}  // namespace strata::core
