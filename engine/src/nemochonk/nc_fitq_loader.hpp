// SPDX-License-Identifier: MIT
// engine/src/nemochonk/nc_fitq_loader.hpp - Native FITQ 2.0 loader & device store for Mistral 5 NemoChonk.
#pragma once

#if defined(STRATA_FITQ_HAVE_CUDA)

#include "nc_config.hpp"
#include "nc_kernels.cuh"
#include "strata/artifact/fitq_probe.hpp"
#include "strata/artifact/fitq_reader.hpp"
#include "strata/kernels/fitq_cuda.hpp"
#include "strata/quant/fitq_codecs.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcFitqStore {
    using FitqArchive          = strata::artifact::fitq::FitqArchive;
    using FitqKind             = strata::artifact::fitq::FitqKind;
    using FitqOpenOptions      = strata::artifact::fitq::FitqOpenOptions;
    using FitqTensor           = strata::artifact::fitq::FitqTensor;
    using FitqCode             = strata::quant::fitq::FitqCode;
    using FitqDeviceExpertDesc = strata::kernels::fitq::FitqDeviceExpertDesc;
    using FitqDeviceMatrix     = strata::kernels::fitq::FitqDeviceMatrix;
    using FitqMoeActivation    = strata::kernels::fitq::FitqMoeActivation;
    using FitqMoeLayerDevice   = strata::kernels::fitq::FitqMoeLayerDevice;
    using FitqUploadMatrixDesc = strata::kernels::fitq::FitqUploadMatrixDesc;
    using FitqWorkspace        = strata::kernels::fitq::FitqWorkspace;

    FitqArchive archive;
    std::string text_prefix = "model.language_model.";
    std::vector<int> gpu_dev_ids;
    std::vector<std::unique_ptr<FitqWorkspace>> workspaces;
    std::vector<std::unordered_map<std::string, uint32_t*>> shared_signs;
    std::vector<std::vector<void*>> dev_allocs;
    std::deque<FitqDeviceMatrix> matrices;
    std::deque<FitqMoeLayerDevice> moe_layers;
    size_t fitq_linear_count = 0;
    size_t fitq_expert_count = 0;

    ~NcFitqStore() { release(); }

    void release() noexcept {
        for (size_t gi = 0; gi < workspaces.size(); ++gi) {
            if (gi < gpu_dev_ids.size()) (void)cudaSetDevice(gpu_dev_ids[gi]);
            if (workspaces[gi]) workspaces[gi]->release();
        }
        workspaces.clear();
        for (size_t gi = 0; gi < dev_allocs.size(); ++gi) {
            if (gi < gpu_dev_ids.size()) (void)cudaSetDevice(gpu_dev_ids[gi]);
            for (void* p : dev_allocs[gi]) {
                if (p) (void)cudaFree(p);
            }
            dev_allocs[gi].clear();
        }
        dev_allocs.clear();
        shared_signs.clear();
        matrices.clear();
        moe_layers.clear();
        gpu_dev_ids.clear();
        archive.close();
        fitq_linear_count = 0;
        fitq_expert_count = 0;
    }

    static size_t align256(size_t n) noexcept {
        return (n + 255u) & ~size_t(255u);
    }

    bool open(const std::string& model_path, NcConfig& cfg, std::string& err) {
        release();
        FitqOpenOptions fopts;
        fopts.verify_signature = false;
        fopts.verify_weights_sha256 = false;
        fopts.verify_alignment = true;
        fopts.verify_all_tensors = false;
        fopts.verify_source_files = false;
        if (!archive.open(model_path, err, fopts)) return false;

        namespace fs = std::filesystem;
        const fs::path root(archive.root_dir());
        const fs::path cfg_path = root / "config.json";
        if (!parse_nc_config_from_hf_file(cfg_path.string(), cfg, err)) return false;

        if (archive.find("model.language_model.norm.weight") != nullptr) {
            text_prefix = "model.language_model.";
        } else if (archive.find("model.norm.weight") != nullptr) {
            text_prefix = "model.";
        } else {
            err = "FITQ 2.0 archive missing model.language_model.norm.weight / model.norm.weight";
            return false;
        }

        cfg.has_mtp = (archive.find_canonical("mtp.fc") != nullptr ||
                       archive.find_canonical("mtp.fc.weight") != nullptr);
        if (cfg.has_mtp) {
            cfg.mtp_shortcut_moe = cfg.mtp_shortcut_moe &&
                (archive.find("mtp.layers.0.ffn.shortcut_moe_pre_norm.weight") != nullptr);
        }
        return true;
    }

    bool init_gpus(const std::vector<int>& dev_ids, std::string& err) {
        gpu_dev_ids = dev_ids;
        const size_t n = dev_ids.size();
        workspaces.resize(n);
        shared_signs.resize(n);
        dev_allocs.resize(n);
        for (size_t gi = 0; gi < n; ++gi) {
            const cudaError_t rc = cudaSetDevice(dev_ids[gi]);
            if (rc != cudaSuccess) {
                err = std::string("cudaSetDevice failed: ") + cudaGetErrorString(rc);
                return false;
            }
            workspaces[gi] = std::make_unique<FitqWorkspace>();
            if (!workspaces[gi]->init(err)) return false;
        }
        return true;
    }

    bool prewarm_workspaces(int max_decode_t, const NcConfig& cfg, std::string& err, int vocab_out_n = -1) {
        const uint32_t M = static_cast<uint32_t>(std::max(1, max_decode_t));
        const uint32_t K_dense = static_cast<uint32_t>(std::max({cfg.dim, 2 * cfg.dim, cfg.hidden_dim,
                                                                 cfg.expert_hidden_dim,
                                                                 cfg.n_heads * cfg.head_dim, cfg.gdp_o_dim()}));
        const int gdp_stack_n = cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim() + cfg.gdp_o_dim();
        const int dsa_stack_n = cfg.n_heads * cfg.head_dim + 2 * cfg.n_kv_heads * cfg.head_dim;
        const uint32_t N_dense = static_cast<uint32_t>(std::max({cfg.dim, cfg.hidden_dim, cfg.expert_hidden_dim,
                                                                 gdp_stack_n, dsa_stack_n}));
        const uint32_t topk = static_cast<uint32_t>(cfg.num_experts_per_tok);
        const uint32_t L = static_cast<uint32_t>(cfg.expert_latent_dim);
        const uint32_t I = static_cast<uint32_t>(cfg.expert_hidden_dim);
        const uint32_t E = static_cast<uint32_t>(cfg.num_experts);
        const uint32_t a8 = std::max<uint32_t>(128u, archive.a8_block_size());
        const uint32_t head_n = static_cast<uint32_t>(vocab_out_n > 0 ? vocab_out_n : cfg.vocab_size);
        for (size_t gi = 0; gi < workspaces.size(); ++gi) {
            const cudaError_t rc = cudaSetDevice(gpu_dev_ids[gi]);
            if (rc != cudaSuccess) {
                err = std::string("cudaSetDevice(prewarm): ") + cudaGetErrorString(rc);
                return false;
            }
            auto& ws = *workspaces[gi];
            const uint32_t n_out = (gi + 1u == workspaces.size())
                ? std::max<uint32_t>(N_dense, head_n)
                : N_dense;
            // Pre-size decode / MTP-verify scratch so --cuda-graph captures incur zero cudaMalloc.
            if (!ws.ensure_act(M, K_dense, a8, err)) return false;
            if (!ws.ensure_out_tmp(static_cast<size_t>(M) * n_out, err)) return false;
            if (!ws.ensure_gemm_i32(static_cast<size_t>(M) * 4u * 1296u, err)) return false;
            if (cfg.num_moe_layers > 0) {
                const uint32_t tmp_m = std::max<uint32_t>(M, 2u);
                if (!ws.ensure_moe_tmp(tmp_m, topk, I, L, err)) return false;
                if (!ws.ensure_moe_act(M, static_cast<size_t>(M) * topk, L, I, a8, a8, false, err)) return false;
                if (!ws.ensure_moe_plan(E, static_cast<size_t>(M) * topk, err)) return false;
            }
        }
        return true;
    }

    void* dev_alloc_bytes(int gi, size_t nbytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t rc = cudaMalloc(&p, nbytes);
        if (rc != cudaSuccess) {
            err = "FITQ cudaMalloc(" + std::to_string(nbytes / (1024 * 1024)) + " MiB) failed on GPU " +
                  std::to_string(gpu_dev_ids[(size_t)gi]) + ": " + cudaGetErrorString(rc);
            return nullptr;
        }
        dev_allocs[(size_t)gi].push_back(p);
        return p;
    }

    static size_t estimate_tensor_gpu_bytes(const FitqTensor& t) noexcept {
        if (t.kind == FitqKind::Signs) return 0;
        if (t.kind == FitqKind::Packed) {
            if (t.shape.size() != 2) return 0;
            const auto* spec = strata::quant::fitq::code_spec(t.code);
            if (!spec) return 0;
            const size_t N = static_cast<size_t>(t.shape[0]);
            const size_t K = static_cast<size_t>(t.shape[1]);
            size_t tot = align256((N / 16u) * (K / 16u) * static_cast<size_t>(spec->W) * 4u);
            tot += align256(N * sizeof(float));
            if (t.rot_out > 1u) tot += align256(((N + 31u) / 32u) * 4u);
            if (!t.output_mask.empty()) tot += align256(((N + 31u) / 32u) * 4u);
            return tot;
        }
        if (t.kind == FitqKind::Plain8) {
            if (t.shape.size() != 2) return 0;
            const size_t N = static_cast<size_t>(t.shape[0]);
            const size_t K = static_cast<size_t>(t.shape[1]);
            size_t tot = align256(N * K);
            tot += align256(N * sizeof(float));
            if (t.rot_out > 1u) tot += align256(((N + 31u) / 32u) * 4u);
            if (!t.output_mask.empty()) tot += align256(((N + 31u) / 32u) * 4u);
            return tot;
        }
        if (t.kind == FitqKind::Exact) {
            if (t.dtype == "U8" && t.name.size() > 12 &&
                t.name.compare(t.name.size() - 12, 12, ".output_mask") == 0) {
                return 0;  // already accounted on parent .pre_mask tensor
            }
            size_t numel = 1;
            for (int64_t d : t.shape) numel *= static_cast<size_t>(std::max<int64_t>(1, d));
            const size_t esz = (t.dtype == "F32") ? 4u : 2u;  // F16/BF16 uploaded as BF16 (2 B)
            return align256(numel * esz);
        }
        return 0;
    }

    void estimate_layout_bytes(int n_blocks, std::vector<size_t>& block_bytes,
                               size_t& head_bytes, size_t& mtp_bytes) const {
        block_bytes.assign(static_cast<size_t>(n_blocks), 0u);
        head_bytes = 0;
        mtp_bytes = 0;
        const std::string layer_pref = text_prefix + "layers.";
        const std::string emb_name = text_prefix + "embed_tokens.weight";
        for (const auto& [name, t] : archive.tensors()) {
            if (name == emb_name) continue;
            if (name.rfind("model.vision_tower.", 0) == 0 || name.rfind("model.multi_modal_projector.", 0) == 0) continue;
            const size_t b = estimate_tensor_gpu_bytes(t);
            if (b == 0) continue;
            if (name.rfind(layer_pref, 0) == 0) {
                const size_t p0 = layer_pref.size();
                const size_t dot = name.find('.', p0);
                if (dot != std::string::npos) {
                    const int bi = std::atoi(name.substr(p0, dot - p0).c_str());
                    if (bi >= 0 && bi < n_blocks) block_bytes[(size_t)bi] += b;
                }
            } else if (name.rfind("mtp.", 0) == 0) {
                mtp_bytes += b;
            } else if (name == "lm_head" || name == "lm_head.weight" || name == "lm_head.pre_mask" ||
                       name.rfind(text_prefix + "norm", 0) == 0 ||
                       name.rfind(text_prefix + "wide_residual_readout", 0) == 0) {
                head_bytes += b;
            }
        }
    }

    size_t total_gpu_bytes(int n_blocks, bool include_mtp) const {
        std::vector<size_t> bb;
        size_t hb = 0, mb = 0;
        estimate_layout_bytes(n_blocks, bb, hb, mb);
        size_t tot = hb + (include_mtp ? mb : 0u);
        for (size_t x : bb) tot += x;
        return tot;
    }

    const FitqTensor* find_linear_tensor(const std::string& base_name) const {
        const FitqTensor* t = archive.find_canonical(base_name);
        if (!t) t = archive.find_canonical(base_name + ".weight");
        return t;
    }

    bool read_exact_as_bf16(const FitqTensor& t, size_t expect_elems, std::vector<uint16_t>& out, std::string& err) const {
        if (t.kind != FitqKind::Exact) {
            std::vector<float> f32;
            if (!archive.decode_tensor_f32(t.name, f32, err)) return false;
            if (f32.size() != expect_elems) {
                err = "FITQ tensor " + t.name + ": element count mismatch";
                return false;
            }
            out.resize(expect_elems);
            for (size_t i = 0; i < expect_elems; ++i) out[i] = nc_dq::f32_to_bf16_rn(f32[i]);
            return true;
        }
        std::vector<uint8_t> raw;
        if (!archive.read_part_bytes(t.data, raw, err)) return false;
        out.resize(expect_elems);
        if (t.dtype == "BF16") {
            if (raw.size() != expect_elems * 2u) { err = "FITQ BF16 size mismatch: " + t.name; return false; }
            std::memcpy(out.data(), raw.data(), raw.size());
        } else if (t.dtype == "F16") {
            if (raw.size() != expect_elems * 2u) { err = "FITQ F16 size mismatch: " + t.name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < expect_elems; ++i) out[i] = nc_dq::f32_to_bf16_rn(nc_dq::fp16_to_f32(src[i]));
        } else if (t.dtype == "F32") {
            if (raw.size() != expect_elems * 4u) { err = "FITQ F32 size mismatch: " + t.name; return false; }
            const auto* src = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < expect_elems; ++i) out[i] = nc_dq::f32_to_bf16_rn(src[i]);
        } else {
            err = "FITQ unsupported exact dtype '" + t.dtype + "' for BF16 load of " + t.name;
            return false;
        }
        return true;
    }

    bool read_exact_as_f32(const FitqTensor& t, size_t expect_elems, std::vector<float>& out, std::string& err) const {
        if (!archive.decode_tensor_f32(t.name, out, err)) return false;
        if (out.size() != expect_elems) {
            err = "FITQ tensor " + t.name + ": expected " + std::to_string(expect_elems) +
                  " floats, got " + std::to_string(out.size());
            return false;
        }
        return true;
    }

    bool read_embeddings_bf16(std::unique_ptr<uint8_t[]>& dst, int vocab_size, int dim, std::string& err) const {
        const std::string name = text_prefix + "embed_tokens.weight";
        const FitqTensor* t = archive.find(name);
        if (!t) t = archive.find("model.embed_tokens.weight");
        if (!t) { err = "FITQ missing embedding tensor " + name; return false; }
        const size_t elems = static_cast<size_t>(vocab_size) * static_cast<size_t>(dim);
        dst.reset(new uint8_t[elems * 2u]);
        if (t->kind == FitqKind::Exact && t->dtype == "BF16") {
            std::vector<uint8_t> raw;
            if (!archive.read_part_bytes(t->data, raw, err)) return false;
            if (raw.size() != elems * 2u) { err = "FITQ embed_tokens BF16 byte size mismatch"; return false; }
            std::memcpy(dst.get(), raw.data(), raw.size());
            return true;
        }
        std::vector<uint16_t> bf;
        if (!read_exact_as_bf16(*t, elems, bf, err)) return false;
        std::memcpy(dst.get(), bf.data(), elems * 2u);
        return true;
    }

    bool upload_bf16_vec_slice(int gi, cudaStream_t stream, const std::string& name,
                               size_t full_count, size_t off, size_t sub_count,
                               __nv_bfloat16*& d_out, std::string& err) {
        if (off + sub_count > full_count) {
            err = "FITQ BF16 slice out of range: " + name;
            return false;
        }
        const FitqTensor* t = archive.find(name);
        if (!t) { err = "FITQ missing BF16 tensor: " + name; return false; }
        std::vector<uint16_t> bf;
        if (!read_exact_as_bf16(*t, full_count, bf, err)) return false;
        d_out = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, sub_count * sizeof(__nv_bfloat16), err));
        if (!d_out) return false;
        const cudaError_t rc = cudaMemcpyAsync(d_out, bf.data() + off, sub_count * 2u, cudaMemcpyHostToDevice, stream);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(bf16): ") + cudaGetErrorString(rc); return false; }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool upload_bf16_vec(int gi, cudaStream_t stream, const std::string& name, size_t count,
                         __nv_bfloat16*& d_out, std::string& err) {
        return upload_bf16_vec_slice(gi, stream, name, count, 0u, count, d_out, err);
    }

    bool upload_f32_vec_slice(int gi, cudaStream_t stream, const std::string& name,
                              size_t full_count, size_t off, size_t sub_count,
                              float*& d_out, std::string& err) {
        if (off + sub_count > full_count) {
            err = "FITQ F32 slice out of range: " + name;
            return false;
        }
        const FitqTensor* t = archive.find(name);
        if (!t) { err = "FITQ missing F32 tensor: " + name; return false; }
        std::vector<float> vals;
        if (!read_exact_as_f32(*t, full_count, vals, err)) return false;
        d_out = static_cast<float*>(dev_alloc_bytes(gi, sub_count * sizeof(float), err));
        if (!d_out) return false;
        const cudaError_t rc = cudaMemcpyAsync(d_out, vals.data() + off, sub_count * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(f32): ") + cudaGetErrorString(rc); return false; }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool upload_f32_vec(int gi, cudaStream_t stream, const std::string& name, size_t count,
                        float*& d_out, std::string& err) {
        return upload_f32_vec_slice(gi, stream, name, count, 0u, count, d_out, err);
    }

    const uint32_t* get_or_upload_sign_in_slice(int gi, cudaStream_t stream, const std::string& sign_name,
                                                uint32_t col0, uint32_t col_n, std::string& err) {
        if (sign_name.empty()) return nullptr;
        const std::string key = (col0 == 0u && col_n == 0u)
            ? sign_name
            : (sign_name + "#c" + std::to_string(col0) + ":" + std::to_string(col_n));
        auto& cache = shared_signs[(size_t)gi];
        const auto it = cache.find(key);
        if (it != cache.end()) return it->second;

        const FitqTensor* st = archive.find(sign_name);
        if (!st || st->kind != FitqKind::Signs) {
            err = "FITQ missing signs tensor: " + sign_name;
            return nullptr;
        }
        std::vector<uint8_t> raw;
        if (!archive.read_part_bytes(st->bits, raw, err)) return nullptr;
        const uint8_t* src_ptr = raw.data();
        size_t copy_bytes = raw.size();
        if (col_n > 0u) {
            if ((col0 & 31u) != 0u || (col_n & 31u) != 0u) {
                err = "FITQ sign_in slice not 32-bit aligned: " + sign_name;
                return nullptr;
            }
            const size_t byte_off = static_cast<size_t>(col0 / 32u) * 4u;
            copy_bytes = static_cast<size_t>(col_n / 32u) * 4u;
            if (byte_off + copy_bytes > raw.size()) {
                err = "FITQ sign_in slice out of range: " + sign_name;
                return nullptr;
            }
            src_ptr = raw.data() + byte_off;
        }
        uint32_t* d_ptr = static_cast<uint32_t*>(dev_alloc_bytes(gi, align256(copy_bytes), err));
        if (!d_ptr) return nullptr;
        const cudaError_t rc = cudaMemcpyAsync(d_ptr, src_ptr, copy_bytes, cudaMemcpyHostToDevice, stream);
        if (rc != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "FITQ upload sign_in failed: " + sign_name;
            return nullptr;
        }
        cache.emplace(key, d_ptr);
        return d_ptr;
    }

    const uint32_t* get_or_upload_sign_in(int gi, cudaStream_t stream, const std::string& sign_name, std::string& err) {
        return get_or_upload_sign_in_slice(gi, stream, sign_name, 0u, 0u, err);
    }

    bool upload_fitq_matrix_into(int gi, cudaStream_t stream, const FitqTensor& t,
                                 void* d_buf, size_t d_buf_bytes,
                                 FitqDeviceMatrix& out_mat, std::string& err) {
        if (t.kind != FitqKind::Packed && t.kind != FitqKind::Plain8) {
            err = "FITQ tensor " + t.name + " is not packed or plain8";
            return false;
        }
        if (t.shape.size() != 2) {
            err = "FITQ tensor " + t.name + " is not 2D";
            return false;
        }
        std::vector<uint8_t> w_raw, sr_raw, sout_raw;
        auto view_part = [&](const strata::artifact::fitq::FitqPartLoc& loc,
                             std::vector<uint8_t>& owned,
                             const uint8_t*& ptr, size_t& sz) -> bool {
            std::string perr;
            if (const uint8_t* p = archive.part_ptr(loc, perr); p != nullptr) {
                ptr = p;
                sz = static_cast<size_t>(loc.size);
                return true;
            }
            if (!archive.read_part_bytes(loc, owned, err)) return false;
            ptr = owned.data();
            sz = owned.size();
            return true;
        };
        const uint8_t* w_ptr = nullptr; size_t w_sz = 0;
        const uint8_t* sr_ptr = nullptr; size_t sr_sz = 0;
        const uint8_t* sout_ptr = nullptr; size_t sout_sz = 0;
        if (t.kind == FitqKind::Packed) {
            if (!view_part(t.streams, w_raw, w_ptr, w_sz)) return false;
        } else {
            if (!view_part(t.u8, w_raw, w_ptr, w_sz)) return false;
        }
        if (!view_part(t.s_row, sr_raw, sr_ptr, sr_sz)) return false;
        if (t.rot_out > 1u && !view_part(t.out_signs, sout_raw, sout_ptr, sout_sz)) return false;

        std::vector<uint32_t> mask_bits;
        if (!t.output_mask.empty()) {
            if (!archive.read_output_mask_bits(t, mask_bits, err)) return false;
        }

        const uint32_t* d_sin = nullptr;
        if (t.rot_in > 1u) {
            d_sin = get_or_upload_sign_in(gi, stream, t.sign_in, err);
            if (!d_sin) return false;
        }

        FitqUploadMatrixDesc desc{};
        desc.code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
        desc.src_order = t.tile_order;
        desc.N = static_cast<uint32_t>(t.shape[0]);
        desc.K = static_cast<uint32_t>(t.shape[1]);
        desc.rot_in = t.rot_in;
        desc.rot_out = t.rot_out;
        desc.a8_block_size = archive.a8_block_size();
        desc.unit = (t.kind == FitqKind::Plain8) ? 1.0f : t.unit;
        desc.h_weights = w_ptr;
        desc.weight_bytes = w_sz;
        desc.h_srow_fp32 = reinterpret_cast<const float*>(sr_ptr);
        desc.d_sign_in_shared = d_sin;
        desc.h_sign_out = (sout_ptr == nullptr) ? nullptr : reinterpret_cast<const uint32_t*>(sout_ptr);
        desc.h_output_mask = mask_bits.empty() ? nullptr : mask_bits.data();

        if (!strata::kernels::fitq::fitq_upload_matrix(desc, d_buf, d_buf_bytes, out_mat, stream, err)) {
            return false;
        }
        return true;
    }

    // Thread-safe host packer for a 2D slice [row0..row0+N_sub) x [col0..col0+K_sub) producing the exact
    // 256-byte-aligned OutputMajor device layout of fitq_upload_matrix (zero CUDA calls).
    bool pack_fitq_matrix_slice_to_host(const FitqTensor& t,
                                        uint32_t row0, uint32_t N_sub,
                                        uint32_t col0, uint32_t K_sub,
                                        const uint32_t* d_sin_shared,
                                        uint8_t* h_dst,
                                        uint8_t* d_dst,
                                        size_t buf_bytes,
                                        FitqDeviceMatrix& out_mat,
                                        std::string& err) const {
        out_mat = FitqDeviceMatrix{};
        if (t.kind != FitqKind::Packed && t.kind != FitqKind::Plain8) {
            err = "FITQ tensor " + t.name + " is not packed or plain8";
            return false;
        }
        if (t.shape.size() != 2) {
            err = "FITQ tensor " + t.name + " is not 2D";
            return false;
        }
        const FitqCode code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
        const auto* spec = strata::quant::fitq::code_spec(code);
        if (!spec) {
            err = "FITQ unsupported code for " + t.name;
            return false;
        }
        const uint32_t N = static_cast<uint32_t>(t.shape[0]);
        const uint32_t K = static_cast<uint32_t>(t.shape[1]);
        if (N_sub == 0u || K_sub == 0u || row0 + N_sub > N || col0 + K_sub > K ||
            (N % 16u) != 0u || (K % 16u) != 0u ||
            (row0 % 16u) != 0u || (N_sub % 16u) != 0u ||
            (col0 % 16u) != 0u || (K_sub % 16u) != 0u) {
            err = "FITQ matrix slice dims invalid or not multiples of 16: " + t.name;
            return false;
        }
        if (t.rot_in > 1u && ((col0 % t.rot_in) != 0u || (K_sub % t.rot_in) != 0u || (col0 & 31u) != 0u || (K_sub & 31u) != 0u)) {
            err = "FITQ column slice not aligned to rot_in for " + t.name;
            return false;
        }
        if (t.rot_out > 1u && ((row0 % t.rot_out) != 0u || (N_sub % t.rot_out) != 0u || (row0 & 31u) != 0u || (N_sub & 31u) != 0u)) {
            err = "FITQ row slice not aligned to rot_out for " + t.name;
            return false;
        }
        if (!t.output_mask.empty() && ((row0 & 31u) != 0u || (N_sub & 31u) != 0u)) {
            err = "FITQ row slice not aligned to output_mask word boundary for " + t.name;
            return false;
        }
        if (t.rot_in > 1u && d_sin_shared == nullptr) {
            err = "FITQ pack_fitq_matrix_slice_to_host requires pre-uploaded d_sin_shared for " + t.name;
            return false;
        }

        std::vector<uint8_t> w_raw, sr_raw, sout_raw;
        auto view_part = [&](const strata::artifact::fitq::FitqPartLoc& loc,
                             std::vector<uint8_t>& owned,
                             const uint8_t*& ptr, size_t& sz) -> bool {
            std::string perr;
            if (const uint8_t* p = archive.part_ptr(loc, perr); p != nullptr) {
                ptr = p;
                sz = static_cast<size_t>(loc.size);
                return true;
            }
            if (!archive.read_part_bytes(loc, owned, err)) return false;
            ptr = owned.data();
            sz = owned.size();
            return true;
        };

        const uint8_t* w_ptr = nullptr; size_t w_sz = 0;
        const uint8_t* sr_ptr = nullptr; size_t sr_sz = 0;
        const uint8_t* sout_ptr = nullptr; size_t sout_sz = 0;
        const bool is_plain8 = (code == FitqCode::Plain8);
        if (is_plain8) {
            if (!view_part(t.u8, w_raw, w_ptr, w_sz)) return false;
        } else {
            if (!view_part(t.streams, w_raw, w_ptr, w_sz)) return false;
        }
        if (!view_part(t.s_row, sr_raw, sr_ptr, sr_sz)) return false;
        if (t.rot_out > 1u && !view_part(t.out_signs, sout_raw, sout_ptr, sout_sz)) return false;

        std::vector<uint32_t> mask_bits;
        if (!t.output_mask.empty()) {
            if (!archive.read_output_mask_bits(t, mask_bits, err)) return false;
        }

        const size_t full_w_bytes = is_plain8
            ? (static_cast<size_t>(N) * static_cast<size_t>(K))
            : (static_cast<size_t>(N / 16u) * static_cast<size_t>(K / 16u) * static_cast<size_t>(spec->W) * 4u);
        const size_t sub_w_bytes = is_plain8
            ? (static_cast<size_t>(N_sub) * static_cast<size_t>(K_sub))
            : (static_cast<size_t>(N_sub / 16u) * static_cast<size_t>(K_sub / 16u) * static_cast<size_t>(spec->W) * 4u);
        const size_t sr_bytes = static_cast<size_t>(N_sub) * sizeof(float);
        const size_t sout_bytes = (t.rot_out > 1u) ? (((static_cast<size_t>(N_sub) + 31u) / 32u) * 4u) : 0u;
        const size_t mask_bytes = !mask_bits.empty() ? (((static_cast<size_t>(N_sub) + 31u) / 32u) * 4u) : 0u;
        if (w_sz < full_w_bytes || sr_sz < static_cast<size_t>(row0 + N_sub) * sizeof(float) ||
            (t.rot_out > 1u && sout_sz < static_cast<size_t>((row0 + N_sub + 31u) / 32u) * 4u) ||
            (!mask_bits.empty() && mask_bits.size() < static_cast<size_t>((row0 + N_sub + 31u) / 32u))) {
            err = "FITQ truncated payload for " + t.name;
            return false;
        }
        const size_t need = align256(sub_w_bytes) + align256(sr_bytes) +
                            (sout_bytes ? align256(sout_bytes) : 0u) +
                            (mask_bytes ? align256(mask_bytes) : 0u);
        if (need > buf_bytes) {
            err = "FITQ staging buffer too small for " + t.name;
            return false;
        }

        size_t off = 0;
        void* d_w = d_dst + off;
        if (is_plain8) {
            if (col0 == 0u && K_sub == K) {
                std::memcpy(h_dst + off, w_ptr + static_cast<size_t>(row0) * K, sub_w_bytes);
            } else {
                for (uint32_t r = 0u; r < N_sub; ++r) {
                    std::memcpy(h_dst + off + static_cast<size_t>(r) * K_sub,
                                w_ptr + static_cast<size_t>(row0 + r) * K + col0,
                                K_sub);
                }
            }
        } else {
            const size_t nt = N / 16u;
            const size_t kt = K / 16u;
            const size_t i0 = row0 / 16u;
            const size_t j0 = col0 / 16u;
            const size_t nt_sub = N_sub / 16u;
            const size_t kt_sub = K_sub / 16u;
            const size_t W = static_cast<size_t>(spec->W);
            const auto* src = reinterpret_cast<const uint32_t*>(w_ptr);
            auto* dst = reinterpret_cast<uint32_t*>(h_dst + off);
            if (t.tile_order == strata::quant::fitq::TileOrder::InputMajor) {
                for (size_t i = 0; i < nt_sub; ++i) {
                    for (size_t j = 0; j < kt_sub; ++j) {
                        std::memcpy(dst + (i * kt_sub + j) * W,
                                    src + ((j0 + j) * nt + (i0 + i)) * W,
                                    W * sizeof(uint32_t));
                    }
                }
            } else if (col0 == 0u && K_sub == K) {
                std::memcpy(dst, src + (i0 * kt) * W, sub_w_bytes);
            } else {
                for (size_t i = 0; i < nt_sub; ++i) {
                    std::memcpy(dst + (i * kt_sub) * W,
                                src + ((i0 + i) * kt + j0) * W,
                                kt_sub * W * sizeof(uint32_t));
                }
            }
        }
        off += align256(sub_w_bytes);

        float* d_sr = reinterpret_cast<float*>(d_dst + off);
        std::memcpy(h_dst + off, reinterpret_cast<const float*>(sr_ptr) + row0, sr_bytes);
        off += align256(sr_bytes);

        const uint32_t* d_sout = nullptr;
        if (sout_bytes > 0u) {
            d_sout = reinterpret_cast<const uint32_t*>(d_dst + off);
            std::memcpy(h_dst + off, reinterpret_cast<const uint32_t*>(sout_ptr) + (row0 / 32u), sout_bytes);
            off += align256(sout_bytes);
        }

        const uint32_t* d_omask = nullptr;
        if (mask_bytes > 0u) {
            d_omask = reinterpret_cast<const uint32_t*>(d_dst + off);
            std::memcpy(h_dst + off, mask_bits.data() + (row0 / 32u), mask_bytes);
            off += align256(mask_bytes);
        }

        out_mat.code = code;
        out_mat.N = N_sub;
        out_mat.K = K_sub;
        out_mat.rot_in = t.rot_in;
        out_mat.rot_out = t.rot_out;
        out_mat.a8_block_size = archive.a8_block_size();
        out_mat.unit = is_plain8 ? 1.0f : t.unit;
        out_mat.centre = spec->centre();
        out_mat.needs_s8_bias = spec->needs_s8_bias;
        out_mat.d_weights = d_w;
        out_mat.d_srow = d_sr;
        out_mat.d_sign_in = d_sin_shared;
        out_mat.d_sign_out = d_sout;
        out_mat.d_output_mask = d_omask;
        return true;
    }

    bool pack_fitq_matrix_to_host(const FitqTensor& t,
                                  const uint32_t* d_sin_shared,
                                  uint8_t* h_dst,
                                  uint8_t* d_dst,
                                  size_t buf_bytes,
                                  FitqDeviceMatrix& out_mat,
                                  std::string& err) const {
        if (t.shape.size() != 2) {
            err = "FITQ tensor " + t.name + " is not 2D";
            return false;
        }
        return pack_fitq_matrix_slice_to_host(
            t, 0u, static_cast<uint32_t>(t.shape[0]), 0u, static_cast<uint32_t>(t.shape[1]),
            d_sin_shared, h_dst, d_dst, buf_bytes, out_mat, err);
    }

    struct StackedSliceItem {
        std::string name;
        int full_N = 0;
        int row0 = 0;
        int sub_N = 0;
    };

    // Vertically stack row-sliced FITQ 2.0 projections sharing (code, K, rot_in, sign_in, rot_out) into one matrix.
    bool upload_stacked_linear_slice(int gi, cudaStream_t stream,
                                     const std::vector<StackedSliceItem>& items,
                                     int expect_K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.size() < 2u) return true;
        std::vector<const FitqTensor*> ts;
        ts.reserve(items.size());
        int total_N = 0;
        bool any_mask = false;
        for (const auto& it : items) {
            const FitqTensor* t = find_linear_tensor(it.name);
            if (!t) {
                err = "FITQ missing linear tensor: " + it.name;
                return false;
            }
            if (t->shape.size() != 2 || t->shape[0] != it.full_N || t->shape[1] != expect_K ||
                it.row0 < 0 || it.sub_N <= 0 || it.row0 + it.sub_N > it.full_N) {
                err = "FITQ linear slice shape mismatch for " + t->name;
                return false;
            }
            ts.push_back(t);
            total_N += it.sub_N;
            if (!t->output_mask.empty()) any_mask = true;
        }

        const FitqTensor& t0 = *ts[0];
        if (t0.kind != FitqKind::Packed && t0.kind != FitqKind::Plain8) return true;
        if (t0.rot_in <= 1u || t0.sign_in.empty()) return true;
        if (t0.rot_out != 1u && t0.rot_out != 128u) return true;
        const bool is_plain8 = (t0.kind == FitqKind::Plain8);
        const FitqCode code = is_plain8 ? FitqCode::Plain8 : t0.code;
        const auto* spec = strata::quant::fitq::code_spec(code);
        if (!spec) return true;
        const uint32_t row_align = std::max<uint32_t>(
            std::max<uint32_t>(16u, t0.rot_out),
            (t0.rot_out > 1u || any_mask) ? 32u : 16u);
        for (size_t i = 0; i < ts.size(); ++i) {
            const FitqTensor& ti = *ts[i];
            if (ti.kind != t0.kind) return true;
            if (!is_plain8 && ti.code != t0.code) return true;
            if (ti.rot_in != t0.rot_in || ti.sign_in != t0.sign_in || ti.rot_out != t0.rot_out) return true;
            if ((static_cast<uint32_t>(items[i].row0) % row_align) != 0u ||
                (static_cast<uint32_t>(items[i].sub_N) % row_align) != 0u) return true;
        }

        const uint32_t N_tot = static_cast<uint32_t>(total_N);
        const uint32_t K = static_cast<uint32_t>(expect_K);
        if ((K % 16u) != 0u) return true;

        const size_t kt = K / 16u;
        const size_t W = static_cast<size_t>(spec->W);
        const size_t w_bytes_tot = is_plain8
            ? (static_cast<size_t>(N_tot) * static_cast<size_t>(K))
            : (static_cast<size_t>(N_tot / 16u) * kt * W * 4u);
        std::vector<uint8_t> h_weights(w_bytes_tot);
        std::vector<float> h_srow(N_tot);
        std::vector<uint32_t> h_sout(t0.rot_out > 1u ? (N_tot / 32u) : 0u, 0u);
        std::vector<uint32_t> h_mask(any_mask ? (N_tot / 32u) : 0u, 0xFFFFFFFFu);

        uint32_t dst_row = 0u;
        for (size_t idx = 0; idx < ts.size(); ++idx) {
            const FitqTensor& t = *ts[idx];
            const uint32_t full_Ni = static_cast<uint32_t>(items[idx].full_N);
            const uint32_t src_r0 = static_cast<uint32_t>(items[idx].row0);
            const uint32_t sub_Ni = static_cast<uint32_t>(items[idx].sub_N);
            std::vector<uint8_t> w_raw, sr_raw, sout_raw;
            auto view_part = [&](const strata::artifact::fitq::FitqPartLoc& loc,
                                 std::vector<uint8_t>& owned,
                                 const uint8_t*& ptr, size_t& sz) -> bool {
                std::string perr;
                if (const uint8_t* p = archive.part_ptr(loc, perr); p != nullptr) {
                    ptr = p;
                    sz = static_cast<size_t>(loc.size);
                    return true;
                }
                if (!archive.read_part_bytes(loc, owned, err)) return false;
                ptr = owned.data();
                sz = owned.size();
                return true;
            };
            const uint8_t* w_ptr = nullptr; size_t w_sz = 0;
            const uint8_t* sr_ptr = nullptr; size_t sr_sz = 0;
            const uint8_t* sout_ptr = nullptr; size_t sout_sz = 0;
            if (is_plain8) {
                if (!view_part(t.u8, w_raw, w_ptr, w_sz)) return false;
                if (w_sz < static_cast<size_t>(full_Ni) * K) { err = "FITQ truncated plain8 weights for " + t.name; return false; }
                std::memcpy(h_weights.data() + static_cast<size_t>(dst_row) * K,
                            w_ptr + static_cast<size_t>(src_r0) * K,
                            static_cast<size_t>(sub_Ni) * K);
            } else {
                if (!view_part(t.streams, w_raw, w_ptr, w_sz)) return false;
                const size_t full_nt = full_Ni / 16u;
                const size_t i0 = src_r0 / 16u;
                const size_t sub_nt = sub_Ni / 16u;
                if (w_sz < full_nt * kt * W * 4u) { err = "FITQ truncated packed weights for " + t.name; return false; }
                auto* dst_u32 = reinterpret_cast<uint32_t*>(h_weights.data()) + static_cast<size_t>(dst_row / 16u) * kt * W;
                const auto* src_u32 = reinterpret_cast<const uint32_t*>(w_ptr);
                if (t.tile_order == strata::quant::fitq::TileOrder::InputMajor) {
                    for (size_t i = 0; i < sub_nt; ++i) {
                        for (size_t j = 0; j < kt; ++j) {
                            std::memcpy(dst_u32 + (i * kt + j) * W,
                                        src_u32 + (j * full_nt + (i0 + i)) * W,
                                        W * sizeof(uint32_t));
                        }
                    }
                } else {
                    std::memcpy(dst_u32, src_u32 + (i0 * kt) * W, sub_nt * kt * W * sizeof(uint32_t));
                }
            }
            if (!view_part(t.s_row, sr_raw, sr_ptr, sr_sz)) return false;
            if (sr_sz < static_cast<size_t>(src_r0 + sub_Ni) * sizeof(float)) { err = "FITQ truncated s_row for " + t.name; return false; }
            const float* sr_f = reinterpret_cast<const float*>(sr_ptr) + src_r0;
            const float unit_i = is_plain8 ? 1.0f : t.unit;
            for (uint32_t r = 0u; r < sub_Ni; ++r) {
                h_srow[dst_row + r] = sr_f[r] * unit_i;
            }
            if (t0.rot_out > 1u) {
                if (!view_part(t.out_signs, sout_raw, sout_ptr, sout_sz)) return false;
                const size_t sb = static_cast<size_t>(sub_Ni / 32u) * 4u;
                if (sout_sz < static_cast<size_t>((src_r0 + sub_Ni) / 32u) * 4u) { err = "FITQ truncated out_signs for " + t.name; return false; }
                std::memcpy(h_sout.data() + (dst_row / 32u),
                            reinterpret_cast<const uint32_t*>(sout_ptr) + (src_r0 / 32u), sb);
            }
            if (any_mask && !t.output_mask.empty()) {
                std::vector<uint32_t> mb;
                if (!archive.read_output_mask_bits(t, mb, err)) return false;
                if (mb.size() < (src_r0 + sub_Ni) / 32u) { err = "FITQ truncated output_mask for " + t.name; return false; }
                std::memcpy(h_mask.data() + (dst_row / 32u), mb.data() + (src_r0 / 32u), static_cast<size_t>(sub_Ni / 32u) * 4u);
            }
            dst_row += sub_Ni;
        }

        const uint32_t* d_sin = get_or_upload_sign_in(gi, stream, t0.sign_in, err);
        if (!d_sin) return false;

        FitqUploadMatrixDesc desc{};
        desc.code = code;
        desc.src_order = strata::quant::fitq::TileOrder::OutputMajor;
        desc.N = N_tot;
        desc.K = K;
        desc.rot_in = t0.rot_in;
        desc.rot_out = t0.rot_out;
        desc.a8_block_size = archive.a8_block_size();
        desc.unit = 1.0f;
        desc.h_weights = h_weights.data();
        desc.weight_bytes = h_weights.size();
        desc.h_srow_fp32 = h_srow.data();
        desc.d_sign_in_shared = d_sin;
        desc.h_sign_out = h_sout.empty() ? nullptr : h_sout.data();
        desc.h_output_mask = h_mask.empty() ? nullptr : h_mask.data();

        const size_t dev_bytes = strata::kernels::fitq::fitq_matrix_device_bytes(desc);
        if (dev_bytes == 0u) {
            err = "FITQ fitq_matrix_device_bytes returned 0 for stacked projection";
            return false;
        }
        void* d_buf = dev_alloc_bytes(gi, dev_bytes, err);
        if (!d_buf) return false;

        FitqDeviceMatrix mat{};
        if (!strata::kernels::fitq::fitq_upload_matrix(desc, d_buf, dev_bytes, mat, stream, err)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "FITQ sync failed after uploading stacked projection";
            return false;
        }
        matrices.push_back(mat);
        out = NcLinearWeight{};
        out.N = static_cast<int>(N_tot);
        out.K = expect_K;
        out.qtype = NcQuantType::FITQ2;
        out.fitq_mat = &matrices.back();
        out.fitq_ws = workspaces[(size_t)gi].get();
        ++fitq_linear_count;
        stacked = true;
        return true;
    }

    bool upload_stacked_linear(int gi, cudaStream_t stream,
                               const std::vector<std::pair<std::string, int>>& items,
                               int expect_K, NcLinearWeight& out, bool& stacked, std::string& err) {
        std::vector<StackedSliceItem> slices;
        slices.reserve(items.size());
        for (const auto& [name, n] : items) slices.push_back({name, n, 0, n});
        return upload_stacked_linear_slice(gi, stream, slices, expect_K, out, stacked, err);
    }

    bool upload_linear_slice(int gi, cudaStream_t stream, const std::string& base_name,
                             int full_N, int full_K, int row0, int N_sub, int col0, int K_sub,
                             NcLinearWeight& out, std::string& err) {
        const FitqTensor* t = find_linear_tensor(base_name);
        if (!t) {
            err = "FITQ missing linear tensor: " + base_name;
            return false;
        }
        if (t->shape.size() != 2 || t->shape[0] != full_N || t->shape[1] != full_K ||
            row0 < 0 || N_sub <= 0 || row0 + N_sub > full_N ||
            col0 < 0 || K_sub <= 0 || col0 + K_sub > full_K) {
            err = "FITQ linear slice shape mismatch for " + t->name;
            return false;
        }
        out = NcLinearWeight{};
        out.N = N_sub;
        out.K = K_sub;
        if (t->kind == FitqKind::Exact) {
            std::vector<uint16_t> bf;
            const size_t full_elems = static_cast<size_t>(full_N) * static_cast<size_t>(full_K);
            if (!read_exact_as_bf16(*t, full_elems, bf, err)) return false;
            const size_t sub_elems = static_cast<size_t>(N_sub) * static_cast<size_t>(K_sub);
            std::vector<uint16_t> sub(sub_elems);
            for (int r = 0; r < N_sub; ++r) {
                std::memcpy(sub.data() + static_cast<size_t>(r) * K_sub,
                            bf.data() + static_cast<size_t>(row0 + r) * full_K + col0,
                            static_cast<size_t>(K_sub) * sizeof(uint16_t));
            }
            out.bf16 = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, sub_elems * sizeof(__nv_bfloat16), err));
            if (!out.bf16) return false;
            const cudaError_t rc = cudaMemcpyAsync(out.bf16, sub.data(), sub_elems * 2u, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "FITQ upload exact linear slice failed: " + t->name;
                return false;
            }
            out.qtype = NcQuantType::BF16;
            return true;
        }

        // Packed or Plain8 FITQ2 slice
        if (row0 == 0 && N_sub == full_N && col0 == 0 && K_sub == full_K) {
            FitqUploadMatrixDesc probe_desc{};
            probe_desc.code = (t->kind == FitqKind::Plain8) ? FitqCode::Plain8 : t->code;
            probe_desc.N = static_cast<uint32_t>(full_N);
            probe_desc.K = static_cast<uint32_t>(full_K);
            probe_desc.rot_in = t->rot_in;
            probe_desc.rot_out = t->rot_out;
            static const uint32_t kDummyWord = 1u;
            probe_desc.d_sign_in_shared = (t->rot_in > 1u) ? &kDummyWord : nullptr;
            probe_desc.h_sign_out = (t->rot_out > 1u) ? &kDummyWord : nullptr;
            probe_desc.h_output_mask = !t->output_mask.empty() ? &kDummyWord : nullptr;
            const size_t dev_bytes = strata::kernels::fitq::fitq_matrix_device_bytes(probe_desc);
            if (dev_bytes == 0u) {
                err = "FITQ fitq_matrix_device_bytes returned 0 for " + t->name;
                return false;
            }
            void* d_buf = dev_alloc_bytes(gi, dev_bytes, err);
            if (!d_buf) return false;
            FitqDeviceMatrix mat{};
            if (!upload_fitq_matrix_into(gi, stream, *t, d_buf, dev_bytes, mat, err)) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "FITQ sync failed after uploading " + t->name;
                return false;
            }
            matrices.push_back(mat);
            out.qtype = NcQuantType::FITQ2;
            out.fitq_mat = &matrices.back();
            out.fitq_ws = workspaces[(size_t)gi].get();
            ++fitq_linear_count;
            return true;
        }

        const uint32_t* d_sin = nullptr;
        if (t->rot_in > 1u) {
            d_sin = (col0 == 0 && K_sub == full_K)
                ? get_or_upload_sign_in(gi, stream, t->sign_in, err)
                : get_or_upload_sign_in_slice(gi, stream, t->sign_in,
                                              static_cast<uint32_t>(col0), static_cast<uint32_t>(K_sub), err);
            if (!d_sin) return false;
        }
        FitqUploadMatrixDesc probe_desc{};
        probe_desc.code = (t->kind == FitqKind::Plain8) ? FitqCode::Plain8 : t->code;
        probe_desc.N = static_cast<uint32_t>(N_sub);
        probe_desc.K = static_cast<uint32_t>(K_sub);
        probe_desc.rot_in = t->rot_in;
        probe_desc.rot_out = t->rot_out;
        static const uint32_t kDummyWord = 1u;
        probe_desc.d_sign_in_shared = (t->rot_in > 1u) ? &kDummyWord : nullptr;
        probe_desc.h_sign_out = (t->rot_out > 1u) ? &kDummyWord : nullptr;
        probe_desc.h_output_mask = !t->output_mask.empty() ? &kDummyWord : nullptr;
        const size_t dev_bytes = strata::kernels::fitq::fitq_matrix_device_bytes(probe_desc);
        if (dev_bytes == 0u) {
            err = "FITQ fitq_matrix_device_bytes returned 0 for slice of " + t->name;
            return false;
        }
        uint8_t* d_buf = static_cast<uint8_t*>(dev_alloc_bytes(gi, dev_bytes, err));
        if (!d_buf) return false;

        std::vector<uint8_t> h_stage(dev_bytes);
        FitqDeviceMatrix mat{};
        if (!pack_fitq_matrix_slice_to_host(*t, static_cast<uint32_t>(row0), static_cast<uint32_t>(N_sub),
                                            static_cast<uint32_t>(col0), static_cast<uint32_t>(K_sub),
                                            d_sin, h_stage.data(), d_buf, dev_bytes, mat, err)) {
            return false;
        }
        if (cudaMemcpyAsync(d_buf, h_stage.data(), dev_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "FITQ H2D upload failed for slice of " + t->name;
            return false;
        }
        matrices.push_back(mat);
        out.qtype = NcQuantType::FITQ2;
        out.fitq_mat = &matrices.back();
        out.fitq_ws = workspaces[(size_t)gi].get();
        ++fitq_linear_count;
        return true;
    }

    bool upload_linear(int gi, cudaStream_t stream, const std::string& base_name,
                       int expect_N, int expect_K, NcLinearWeight& out, std::string& err) {
        return upload_linear_slice(gi, stream, base_name, expect_N, expect_K, 0, expect_N, 0, expect_K, out, err);
    }

    bool upload_conv1d_split_slice(int gi, cudaStream_t stream, const std::string& name,
                                   int full_dq, int full_dk, int full_dv, int rank, int tp_size,
                                   __nv_bfloat16*& q_conv, __nv_bfloat16*& k_conv, __nv_bfloat16*& v_conv,
                                   std::string& err) {
        if (tp_size <= 0 || rank < 0 || rank >= tp_size ||
            (full_dq % tp_size) != 0 || (full_dk % tp_size) != 0 || (full_dv % tp_size) != 0) {
            err = "FITQ conv1d slice invalid tp_size for " + name;
            return false;
        }
        const FitqTensor* t = archive.find(name);
        if (!t) { err = "FITQ missing conv1d tensor: " + name; return false; }
        const size_t full_nq = static_cast<size_t>(full_dq) * 4u;
        const size_t full_nk = static_cast<size_t>(full_dk) * 4u;
        const size_t full_nv = static_cast<size_t>(full_dv) * 4u;
        std::vector<uint16_t> bf;
        if (!read_exact_as_bf16(*t, full_nq + full_nk + full_nv, bf, err)) return false;
        const size_t sub_nq = full_nq / static_cast<size_t>(tp_size);
        const size_t sub_nk = full_nk / static_cast<size_t>(tp_size);
        const size_t sub_nv = full_nv / static_cast<size_t>(tp_size);
        q_conv = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, sub_nq * 2u, err));
        k_conv = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, sub_nk * 2u, err));
        v_conv = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, sub_nv * 2u, err));
        if (!q_conv || !k_conv || !v_conv) return false;
        if (cudaMemcpyAsync(q_conv, bf.data() + static_cast<size_t>(rank) * sub_nq, sub_nq * 2u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(k_conv, bf.data() + full_nq + static_cast<size_t>(rank) * sub_nk, sub_nk * 2u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(v_conv, bf.data() + full_nq + full_nk + static_cast<size_t>(rank) * sub_nv, sub_nv * 2u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "FITQ upload conv1d slice failed: " + name;
            return false;
        }
        return true;
    }

    bool upload_conv1d_split(int gi, cudaStream_t stream, const std::string& name,
                             int dq, int dk, int dv,
                             __nv_bfloat16*& q_conv, __nv_bfloat16*& k_conv, __nv_bfloat16*& v_conv,
                             std::string& err) {
        return upload_conv1d_split_slice(gi, stream, name, dq, dk, dv, 0, 1, q_conv, k_conv, v_conv, err);
    }

    bool upload_wide_conn(int gi, cudaStream_t stream, const std::string& prefix, int R,
                          float*& d_read, float*& d_write, float*& d_ret, std::string& err) {
        if (!upload_f32_vec(gi, stream, prefix + ".reader.read_logit", static_cast<size_t>(R), d_read, err)) return false;
        if (!upload_f32_vec(gi, stream, prefix + ".writer.write_logit", static_cast<size_t>(R), d_write, err)) return false;
        const std::string ret_hf = prefix + ".writer.retention_logit";
        const std::string ret_cons = prefix + ".writer.discount.retention_logit";
        const std::string& ret_name = (archive.find(ret_hf) != nullptr) ? ret_hf : ret_cons;
        if (!upload_f32_vec(gi, stream, ret_name, static_cast<size_t>(R), d_ret, err)) return false;
        return true;
    }

    bool upload_moe_experts_sharded(int gi, cudaStream_t stream, const std::string& exp_prefix,
                                    const NcConfig& full_cfg, int rank, int tp_size,
                                    const FitqMoeLayerDevice*& out_layer, size_t& out_bytes, std::string& err) {
        const uint32_t E = static_cast<uint32_t>(full_cfg.num_experts);
        const uint32_t L = static_cast<uint32_t>(full_cfg.expert_latent_dim);
        const uint32_t I_full = static_cast<uint32_t>(full_cfg.expert_hidden_dim);
        if (tp_size <= 0 || rank < 0 || rank >= tp_size || (I_full % static_cast<uint32_t>(tp_size)) != 0u) {
            err = "FITQ MoE TP sharding invalid tp_size";
            return false;
        }
        const uint32_t I_sub = I_full / static_cast<uint32_t>(tp_size);
        const uint32_t I_off = static_cast<uint32_t>(rank) * I_sub;

        std::vector<const FitqTensor*> w1_t(E, nullptr), w2_t(E, nullptr);
        std::vector<size_t> w1_off(E, 0), w1_sz(E, 0), w2_off(E, 0), w2_sz(E, 0);
        size_t total_bytes = 0;

        static const uint32_t kDummyWord = 1u;
        std::string shared_w1_sign;
        uint32_t shared_w1_rot = 0;
        bool all_share_w1_sign = true;

        for (uint32_t e = 0; e < E; ++e) {
            const std::string ep = exp_prefix + "." + std::to_string(e);
            w1_t[e] = find_linear_tensor(ep + ".w1");
            w2_t[e] = find_linear_tensor(ep + ".w2");
            if (!w1_t[e] || !w2_t[e]) {
                err = "FITQ missing MoE expert tensor under " + ep;
                return false;
            }
            if ((w1_t[e]->kind != FitqKind::Packed && w1_t[e]->kind != FitqKind::Plain8) ||
                (w2_t[e]->kind != FitqKind::Packed && w2_t[e]->kind != FitqKind::Plain8)) {
                err = "FITQ MoE expert " + ep + " must be packed or plain8";
                return false;
            }
            if (w1_t[e]->shape.size() != 2 || w1_t[e]->shape[0] != static_cast<int64_t>(I_full) ||
                w1_t[e]->shape[1] != static_cast<int64_t>(L) ||
                w2_t[e]->shape.size() != 2 || w2_t[e]->shape[0] != static_cast<int64_t>(L) ||
                w2_t[e]->shape[1] != static_cast<int64_t>(I_full)) {
                err = "FITQ MoE expert shape mismatch at " + ep;
                return false;
            }
            if (e == 0u) {
                shared_w1_sign = w1_t[e]->sign_in;
                shared_w1_rot = w1_t[e]->rot_in;
                if (shared_w1_rot <= 1u || shared_w1_sign.empty()) all_share_w1_sign = false;
            } else if (all_share_w1_sign && (w1_t[e]->rot_in != shared_w1_rot || w1_t[e]->sign_in != shared_w1_sign)) {
                all_share_w1_sign = false;
            }

            auto calc_sz = [](const FitqTensor& t, uint32_t N_sub, uint32_t K_sub) -> size_t {
                FitqUploadMatrixDesc d{};
                d.code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
                d.N = N_sub;
                d.K = K_sub;
                d.rot_in = t.rot_in;
                d.rot_out = t.rot_out;
                d.d_sign_in_shared = (t.rot_in > 1u) ? &kDummyWord : nullptr;
                d.h_sign_out = (t.rot_out > 1u) ? &kDummyWord : nullptr;
                d.h_output_mask = !t.output_mask.empty() ? &kDummyWord : nullptr;
                return strata::kernels::fitq::fitq_matrix_device_bytes(d);
            };
            w1_sz[e] = calc_sz(*w1_t[e], I_sub, L);
            w2_sz[e] = calc_sz(*w2_t[e], L, I_sub);
            if (w1_sz[e] == 0 || w2_sz[e] == 0) {
                err = "FITQ invalid MoE expert matrix size at " + ep;
                return false;
            }
            w1_off[e] = total_bytes;
            total_bytes += align256(w1_sz[e]);
            w2_off[e] = total_bytes;
            total_bytes += align256(w2_sz[e]);
        }

        // Single contiguous device allocation per MoE layer holds all E*2 expert matrices + 2 descriptor tables.
        const size_t desc_bytes = align256(static_cast<size_t>(E) * sizeof(FitqDeviceExpertDesc));
        const size_t d_w1_desc_off = total_bytes;
        total_bytes += desc_bytes;
        const size_t d_w2_desc_off = total_bytes;
        total_bytes += desc_bytes;

        uint8_t* d_base = static_cast<uint8_t*>(dev_alloc_bytes(gi, total_bytes, err));
        if (!d_base) return false;

        FitqMoeLayerDevice layer{};
        layer.n_experts = E;
        layer.hidden_dim = L;
        layer.inter_dim = I_sub;
        layer.a8_block_size = archive.a8_block_size();
        layer.fused_gate_up = true;
        layer.interleaved_gate_up = false;
        layer.activation = FitqMoeActivation::Relu2;
        layer.relu2_clamp_scale = full_cfg.clamp_scale;
        if (all_share_w1_sign) {
            layer.shared_gu_rot_in = shared_w1_rot;
            layer.d_shared_gu_sign_in = get_or_upload_sign_in(gi, stream, shared_w1_sign, err);
            if (!layer.d_shared_gu_sign_in) return false;
        }
        layer.h_gate_up.resize(E);
        layer.h_down.resize(E);

        std::vector<FitqDeviceExpertDesc> h_w1_desc(E), h_w2_desc(E);
        auto fill_desc = [](const FitqDeviceMatrix& dm, FitqDeviceExpertDesc& desc) {
            const auto* sp = strata::quant::fitq::code_spec(dm.code);
            desc.code = static_cast<uint8_t>(dm.code);
            desc.needs_s8_bias = dm.needs_s8_bias ? 1u : 0u;
            desc.w_words = sp ? static_cast<uint16_t>(sp->W) : 0u;
            desc.rot_in = dm.rot_in;
            desc.rot_out = dm.rot_out;
            desc.unit = dm.unit;
            desc.centre = dm.centre;
            desc.d_weights = dm.d_weights;
            desc.d_srow = dm.d_srow;
            desc.d_sign_in = dm.d_sign_in;
            desc.d_sign_out = dm.d_sign_out;
            desc.d_output_mask = dm.d_output_mask;
        };

        // Pre-resolve shared/per-expert sign_in pointers on the main thread (zero CUDA calls inside worker threads).
        std::vector<const uint32_t*> w1_sin(E, nullptr), w2_sin(E, nullptr);
        for (uint32_t e = 0u; e < E; ++e) {
            if (w1_t[e]->rot_in > 1u) {
                w1_sin[e] = (all_share_w1_sign && layer.d_shared_gu_sign_in != nullptr)
                    ? layer.d_shared_gu_sign_in
                    : get_or_upload_sign_in(gi, stream, w1_t[e]->sign_in, err);
                if (!w1_sin[e]) return false;
            }
            if (w2_t[e]->rot_in > 1u) {
                w2_sin[e] = (tp_size == 1)
                    ? get_or_upload_sign_in(gi, stream, w2_t[e]->sign_in, err)
                    : get_or_upload_sign_in_slice(gi, stream, w2_t[e]->sign_in, I_off, I_sub, err);
                if (!w2_sin[e]) return false;
            }
        }

        // Batch experts in bounded host chunks, transposing & packing in parallel across CPU cores
        // and uploading each batch in a single contiguous H2D DMA transfer.
        constexpr uint32_t kBatch = 64u;
        size_t max_batch_bytes = 0u;
        for (uint32_t e0 = 0u; e0 < E; e0 += kBatch) {
            const uint32_t e1 = std::min<uint32_t>(E, e0 + kBatch);
            const size_t b_start = w1_off[e0];
            const size_t b_end = (e1 < E) ? w1_off[e1] : d_w1_desc_off;
            max_batch_bytes = std::max(max_batch_bytes, b_end - b_start);
        }
        std::vector<uint8_t> h_stage(max_batch_bytes);
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        const uint32_t n_threads = std::min<uint32_t>(tp_size > 1 ? 4u : 8u, hw);

        for (uint32_t e0 = 0u; e0 < E; e0 += kBatch) {
            const uint32_t e1 = std::min<uint32_t>(E, e0 + kBatch);
            const size_t b_start = w1_off[e0];
            const size_t b_end = (e1 < E) ? w1_off[e1] : d_w1_desc_off;
            const size_t batch_bytes = b_end - b_start;

            std::atomic<bool> failed{false};
            std::mutex err_mu;
            std::string first_err;
            auto worker = [&](uint32_t tid, uint32_t n_workers) {
                for (uint32_t e = e0 + tid; e < e1; e += n_workers) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    std::string lerr;
                    if (!pack_fitq_matrix_slice_to_host(*w1_t[e], I_off, I_sub, 0u, L, w1_sin[e],
                                                        h_stage.data() + (w1_off[e] - b_start),
                                                        d_base + w1_off[e], w1_sz[e],
                                                        layer.h_gate_up[e], lerr) ||
                        !pack_fitq_matrix_slice_to_host(*w2_t[e], 0u, L, I_off, I_sub, w2_sin[e],
                                                        h_stage.data() + (w2_off[e] - b_start),
                                                        d_base + w2_off[e], w2_sz[e],
                                                        layer.h_down[e], lerr)) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (first_err.empty()) first_err = lerr;
                        return;
                    }
                    fill_desc(layer.h_gate_up[e], h_w1_desc[e]);
                    fill_desc(layer.h_down[e], h_w2_desc[e]);
                }
            };

            const uint32_t nw = std::min<uint32_t>(n_threads, e1 - e0);
            if (nw <= 1u) {
                worker(0u, 1u);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(nw);
                for (uint32_t t = 0u; t < nw; ++t) pool.emplace_back(worker, t, nw);
                for (auto& th : pool) th.join();
            }
            if (failed.load(std::memory_order_relaxed)) {
                err = first_err;
                return false;
            }
            if (cudaMemcpyAsync(d_base + b_start, h_stage.data(), batch_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "FITQ upload MoE expert batch failed: " + exp_prefix;
                return false;
            }
        }

        auto* d_w1_descs = reinterpret_cast<FitqDeviceExpertDesc*>(d_base + d_w1_desc_off);
        auto* d_w2_descs = reinterpret_cast<FitqDeviceExpertDesc*>(d_base + d_w2_desc_off);
        if (cudaMemcpyAsync(d_w1_descs, h_w1_desc.data(), static_cast<size_t>(E) * sizeof(FitqDeviceExpertDesc),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(d_w2_descs, h_w2_desc.data(), static_cast<size_t>(E) * sizeof(FitqDeviceExpertDesc),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "FITQ upload MoE expert descriptors failed: " + exp_prefix;
            return false;
        }

        layer.d_gate_up = d_w1_descs;
        layer.d_down = d_w2_descs;
        moe_layers.push_back(std::move(layer));
        out_layer = &moe_layers.back();
        out_bytes = total_bytes;
        fitq_expert_count += E;
        return true;
    }

    bool upload_moe_experts(int gi, cudaStream_t stream, const std::string& exp_prefix,
                            const NcConfig& cfg,
                            const FitqMoeLayerDevice*& out_layer, size_t& out_bytes, std::string& err) {
        return upload_moe_experts_sharded(gi, stream, exp_prefix, cfg, 0, 1, out_layer, out_bytes, err);
    }
};

}  // namespace strata::nemochonk

#endif  // STRATA_FITQ_HAVE_CUDA
