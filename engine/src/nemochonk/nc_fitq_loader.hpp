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
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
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

    bool prewarm_workspaces(int max_decode_t, const NcConfig& cfg, std::string& err) {
        const uint32_t M = static_cast<uint32_t>(std::max(1, max_decode_t));
        const uint32_t K_dense = static_cast<uint32_t>(std::max({cfg.dim, cfg.hidden_dim, cfg.expert_hidden_dim,
                                                                 cfg.n_heads * cfg.head_dim, cfg.gdp_o_dim()}));
        const uint32_t N_dense = static_cast<uint32_t>(std::max({cfg.dim, cfg.hidden_dim, cfg.expert_hidden_dim,
                                                                 cfg.gdp_k_dim(), cfg.n_heads * cfg.head_dim}));
        const uint32_t topk = static_cast<uint32_t>(cfg.num_experts_per_tok);
        const uint32_t L = static_cast<uint32_t>(cfg.expert_latent_dim);
        const uint32_t I = static_cast<uint32_t>(cfg.expert_hidden_dim);
        const uint32_t E = static_cast<uint32_t>(cfg.num_experts);
        const uint32_t a8 = std::max<uint32_t>(128u, archive.a8_block_size());
        for (size_t gi = 0; gi < workspaces.size(); ++gi) {
            const cudaError_t rc = cudaSetDevice(gpu_dev_ids[gi]);
            if (rc != cudaSuccess) {
                err = std::string("cudaSetDevice(prewarm): ") + cudaGetErrorString(rc);
                return false;
            }
            auto& ws = *workspaces[gi];
            const uint32_t n_out = (gi + 1u == workspaces.size())
                ? std::max<uint32_t>(N_dense, static_cast<uint32_t>(cfg.vocab_size))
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

    bool upload_bf16_vec(int gi, cudaStream_t stream, const std::string& name, size_t count,
                         __nv_bfloat16*& d_out, std::string& err) {
        const FitqTensor* t = archive.find(name);
        if (!t) { err = "FITQ missing BF16 tensor: " + name; return false; }
        std::vector<uint16_t> bf;
        if (!read_exact_as_bf16(*t, count, bf, err)) return false;
        d_out = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, count * sizeof(__nv_bfloat16), err));
        if (!d_out) return false;
        const cudaError_t rc = cudaMemcpyAsync(d_out, bf.data(), count * 2u, cudaMemcpyHostToDevice, stream);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(bf16): ") + cudaGetErrorString(rc); return false; }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool upload_f32_vec(int gi, cudaStream_t stream, const std::string& name, size_t count,
                        float*& d_out, std::string& err) {
        const FitqTensor* t = archive.find(name);
        if (!t) { err = "FITQ missing F32 tensor: " + name; return false; }
        std::vector<float> vals;
        if (!read_exact_as_f32(*t, count, vals, err)) return false;
        d_out = static_cast<float*>(dev_alloc_bytes(gi, count * sizeof(float), err));
        if (!d_out) return false;
        const cudaError_t rc = cudaMemcpyAsync(d_out, vals.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (rc != cudaSuccess) { err = std::string("cudaMemcpyAsync(f32): ") + cudaGetErrorString(rc); return false; }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    const uint32_t* get_or_upload_sign_in(int gi, cudaStream_t stream, const std::string& sign_name, std::string& err) {
        if (sign_name.empty()) return nullptr;
        auto& cache = shared_signs[(size_t)gi];
        const auto it = cache.find(sign_name);
        if (it != cache.end()) return it->second;

        const FitqTensor* st = archive.find(sign_name);
        if (!st || st->kind != FitqKind::Signs) {
            err = "FITQ missing signs tensor: " + sign_name;
            return nullptr;
        }
        std::vector<uint8_t> raw;
        if (!archive.read_part_bytes(st->bits, raw, err)) return nullptr;
        uint32_t* d_ptr = static_cast<uint32_t*>(dev_alloc_bytes(gi, align256(raw.size()), err));
        if (!d_ptr) return nullptr;
        const cudaError_t rc = cudaMemcpyAsync(d_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice, stream);
        if (rc != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "FITQ upload sign_in failed: " + sign_name;
            return nullptr;
        }
        cache.emplace(sign_name, d_ptr);
        return d_ptr;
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

    bool upload_linear(int gi, cudaStream_t stream, const std::string& base_name,
                       int expect_N, int expect_K, NcLinearWeight& out, std::string& err) {
        const FitqTensor* t = find_linear_tensor(base_name);
        if (!t) {
            err = "FITQ missing linear tensor: " + base_name;
            return false;
        }
        if (t->shape.size() != 2 || t->shape[0] != expect_N || t->shape[1] != expect_K) {
            err = "FITQ linear shape mismatch for " + t->name + ": expected [" +
                  std::to_string(expect_N) + "," + std::to_string(expect_K) + "]";
            return false;
        }
        out = NcLinearWeight{};
        out.N = expect_N;
        out.K = expect_K;
        if (t->kind == FitqKind::Exact) {
            std::vector<uint16_t> bf;
            const size_t elems = static_cast<size_t>(expect_N) * static_cast<size_t>(expect_K);
            if (!read_exact_as_bf16(*t, elems, bf, err)) return false;
            out.bf16 = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, elems * sizeof(__nv_bfloat16), err));
            if (!out.bf16) return false;
            const cudaError_t rc = cudaMemcpyAsync(out.bf16, bf.data(), elems * 2u, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "FITQ upload exact linear failed: " + t->name;
                return false;
            }
            out.qtype = NcQuantType::BF16;
            return true;
        }

        // Packed or Plain8 FITQ2 matrix
        FitqUploadMatrixDesc probe_desc{};
        probe_desc.code = (t->kind == FitqKind::Plain8) ? FitqCode::Plain8 : t->code;
        probe_desc.N = static_cast<uint32_t>(expect_N);
        probe_desc.K = static_cast<uint32_t>(expect_K);
        probe_desc.rot_in = t->rot_in;
        probe_desc.rot_out = t->rot_out;
        static const uint32_t kDummyWord = 1u;
        probe_desc.d_sign_in_shared = (t->rot_in > 1u) ? &kDummyWord : nullptr;
        probe_desc.h_sign_out = (t->rot_out > 1u) ? &kDummyWord : nullptr;
        probe_desc.h_output_mask = !t->output_mask.empty() ? &kDummyWord : nullptr;
        const size_t dev_bytes = strata::kernels::fitq::fitq_matrix_device_bytes(probe_desc);
        if (dev_bytes == 0) {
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

    bool upload_conv1d_split(int gi, cudaStream_t stream, const std::string& name,
                             int dq, int dk, int dv,
                             __nv_bfloat16*& q_conv, __nv_bfloat16*& k_conv, __nv_bfloat16*& v_conv,
                             std::string& err) {
        const FitqTensor* t = archive.find(name);
        if (!t) { err = "FITQ missing conv1d tensor: " + name; return false; }
        const size_t nq = static_cast<size_t>(dq) * 4u;
        const size_t nk = static_cast<size_t>(dk) * 4u;
        const size_t nv = static_cast<size_t>(dv) * 4u;
        std::vector<uint16_t> bf;
        if (!read_exact_as_bf16(*t, nq + nk + nv, bf, err)) return false;
        q_conv = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, nq * 2u, err));
        k_conv = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, nk * 2u, err));
        v_conv = static_cast<__nv_bfloat16*>(dev_alloc_bytes(gi, nv * 2u, err));
        if (!q_conv || !k_conv || !v_conv) return false;
        if (cudaMemcpyAsync(q_conv, bf.data(), nq * 2u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(k_conv, bf.data() + nq, nk * 2u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(v_conv, bf.data() + nq + nk, nv * 2u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "FITQ upload conv1d failed: " + name;
            return false;
        }
        return true;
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

    bool upload_moe_experts(int gi, cudaStream_t stream, const std::string& exp_prefix,
                            const NcConfig& cfg,
                            const FitqMoeLayerDevice*& out_layer, size_t& out_bytes, std::string& err) {
        const uint32_t E = static_cast<uint32_t>(cfg.num_experts);
        const uint32_t L = static_cast<uint32_t>(cfg.expert_latent_dim);
        const uint32_t I = static_cast<uint32_t>(cfg.expert_hidden_dim);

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
            if (w1_t[e]->shape.size() != 2 || w1_t[e]->shape[0] != static_cast<int64_t>(I) ||
                w1_t[e]->shape[1] != static_cast<int64_t>(L) ||
                w2_t[e]->shape.size() != 2 || w2_t[e]->shape[0] != static_cast<int64_t>(L) ||
                w2_t[e]->shape[1] != static_cast<int64_t>(I)) {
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

            auto calc_sz = [](const FitqTensor& t) -> size_t {
                FitqUploadMatrixDesc d{};
                d.code = (t.kind == FitqKind::Plain8) ? FitqCode::Plain8 : t.code;
                d.N = static_cast<uint32_t>(t.shape[0]);
                d.K = static_cast<uint32_t>(t.shape[1]);
                d.rot_in = t.rot_in;
                d.rot_out = t.rot_out;
                d.d_sign_in_shared = (t.rot_in > 1u) ? &kDummyWord : nullptr;
                d.h_sign_out = (t.rot_out > 1u) ? &kDummyWord : nullptr;
                d.h_output_mask = !t.output_mask.empty() ? &kDummyWord : nullptr;
                return strata::kernels::fitq::fitq_matrix_device_bytes(d);
            };
            w1_sz[e] = calc_sz(*w1_t[e]);
            w2_sz[e] = calc_sz(*w2_t[e]);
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
        layer.inter_dim = I;
        layer.a8_block_size = archive.a8_block_size();
        layer.fused_gate_up = true;
        layer.interleaved_gate_up = false;
        layer.activation = FitqMoeActivation::Relu2;
        layer.relu2_clamp_scale = cfg.clamp_scale;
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

        for (uint32_t e = 0; e < E; ++e) {
            if (!upload_fitq_matrix_into(gi, stream, *w1_t[e], d_base + w1_off[e], w1_sz[e], layer.h_gate_up[e], err)) {
                return false;
            }
            if (!upload_fitq_matrix_into(gi, stream, *w2_t[e], d_base + w2_off[e], w2_sz[e], layer.h_down[e], err)) {
                return false;
            }
            fill_desc(layer.h_gate_up[e], h_w1_desc[e]);
            fill_desc(layer.h_down[e], h_w2_desc[e]);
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
};

}  // namespace strata::nemochonk

#endif  // STRATA_FITQ_HAVE_CUDA
