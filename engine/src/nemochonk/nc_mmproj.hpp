// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <mutex>
#include <string>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    bool gelu_tanh_approx = false;
    bool native_names = false;  // true for Mistral/NemoChonk GGUF naming (vision_encoder.* / patch_merger.* / vision_language_adapter.*)
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.vision.rope.freq_base",
                                   get_f("nemochonk.vision_encoder.rope_theta",
                                         get_f("clip.rope.freq_base", 10000.0f)));
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;
    cfg.gelu_tanh_approx   = get_i("nemochonk.vision_encoder.projector_gelu_tanh_approximate",
                                   (cfg.projector_type == "nemochonk") ? 1 : 0) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    const bool has_clip = gguf.has("v.patch_embd.weight") && gguf.has("mm.patch_merger.weight");
    const bool has_native = gguf.has("vision_encoder.patch_conv.weight") && gguf.has("patch_merger.merging_layer.weight");
    if (!has_clip && !has_native) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    cfg.native_names = !has_clip && has_native;
    return true;
}

enum class NcVisionMode : int {
    Auto = 0,
    Gpu  = 1,
    Cpu  = 2,
};

inline bool nc_parse_vision_mode(const std::string& s, NcVisionMode& out) {
    if (s.empty() || s == "auto") { out = NcVisionMode::Auto; return true; }
    if (s == "gpu") { out = NcVisionMode::Gpu; return true; }
    if (s == "cpu") { out = NcVisionMode::Cpu; return true; }
    return false;
}

inline const char* nc_vision_mode_name(NcVisionMode m) noexcept {
    if (m == NcVisionMode::Cpu) return "cpu";
    if (m == NcVisionMode::Gpu) return "gpu";
    return "auto";
}

using NcMmprojCpuGemmFn = void (*)(const float* A, const float* B, float* C,
                                   int M, int N, int K, int num_threads) noexcept;
using NcMmprojCpuAttnFn = void (*)(const float* Q, const float* K, const float* V, float* O,
                                   int N, int n_heads, int hd, float scale, int num_threads) noexcept;

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }
    NcVisionMode vision_mode() const { return vision_mode_; }

    void set_cpu_kernels(NcMmprojCpuGemmFn gemm_fn, NcMmprojCpuAttnFn attn_fn) noexcept {
        cpu_gemm_fn_ = gemm_fn;
        cpu_attn_fn_ = attn_fn;
    }

    // Supply the main model's learned [IMG_BREAK] token embedding (token ID 12) when the mmproj GGUF
    // does not carry a duplicate `v.token_embd.img_break` tensor (e.g. native NemoChonk mmproj GGUFs).
    void set_img_break_bf16_if_missing(const uint16_t* row_bf16, int dim) {
        if (!img_break_.empty() || !row_bf16 || dim <= 0) return;
        img_break_.resize((size_t)dim);
        for (int i = 0; i < dim; ++i) {
            uint32_t u = (uint32_t)row_bf16[i] << 16;
            std::memcpy(&img_break_[(size_t)i], &u, 4);
        }
    }

    bool load(const std::string& path, int cuda_dev, std::string& err,
              NcVisionMode mode = NcVisionMode::Auto, int cpu_threads = 0) {
        unload();
        cuda_dev_ = cuda_dev;
        vision_mode_ = mode;
        cpu_threads_ = cpu_threads;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream block weights on demand
        const bool nat = cfg_.native_names;
        if (!gguf_.read_tensor_f32(nat ? "vision_encoder.patch_conv.weight" : "v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32(nat ? "vision_encoder.ln_pre.weight" : "v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32(nat ? "pre_mm_projector_norm.weight" : "mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (!gguf_.read_tensor_f32(nat ? "patch_merger.merging_layer.weight" : "mm.patch_merger.weight", mm_patch_merger_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            const std::string p = nat
                ? ("vision_encoder.transformer.layers." + std::to_string(i))
                : ("v.blk." + std::to_string(i));
            if (!gguf_.read_tensor_f32(p + (nat ? ".attention_norm.weight" : ".ln1.weight"), ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + (nat ? ".ffn_norm.weight" : ".ln2.weight"), ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            img_cache_.clear();
            img_cache_bytes_ = 0;
        }
    }

    static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) { err = "failed to open image file: " + path; return false; }
        const std::streamoff sz = ifs.tellg();
        if (sz <= 0 || (uint64_t)sz > (256ULL << 20)) { err = "invalid image file size: " + path; return false; }
        out.resize((size_t)sz);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) { err = "failed to read image file: " + path; return false; }
        return true;
    }

    static void hash_image_bytes(const uint8_t* data, size_t len, uint64_t& h1, uint64_t& h2) noexcept {
        h1 = 14695981039346656037ULL ^ (uint64_t)len;
        h2 = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ULL);
        for (size_t i = 0; i < len; ++i) {
            h1 ^= (uint64_t)data[i];
            h1 *= 1099511628211ULL;
            h2 ^= ((uint64_t)data[i] + 0x9E3779B97F4A7C15ULL + (h2 << 6) + (h2 >> 2));
            h2 *= 0x94D049BB133111EBULL;
        }
        h1 ^= h1 >> 33; h1 *= 0xFF51AFD7ED558CCDULL; h1 ^= h1 >> 33;
        h2 ^= h2 >> 30; h2 *= 0xBF58476D1CE4E5B9ULL; h2 ^= h2 >> 27;
    }

    bool lookup_cached_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                  int& out_tokens, uint64_t& out_hash) const {
        std::vector<uint8_t> raw;
        std::string ignore_err;
        if (!read_file_bytes(path, raw, ignore_err)) return false;
        uint64_t h1 = 0, h2 = 0;
        hash_image_bytes(raw.data(), raw.size(), h1, h2);
        out_hash = h1 ^ (h2 << 1);
        return cache_lookup(h1, h2, raw.size(), out_bf16, out_tokens);
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err, uint64_t* out_hash = nullptr) const {
        std::vector<uint8_t> raw;
        if (!read_file_bytes(path, raw, err)) return false;
        uint64_t h1 = 0, h2 = 0;
        hash_image_bytes(raw.data(), raw.size(), h1, h2);
        if (out_hash) *out_hash = h1 ^ (h2 << 1);
        if (cache_lookup(h1, h2, raw.size(), out_bf16, out_tokens)) {
            std::fprintf(stderr, "[mmproj] cache hit -> %d vision tokens (0.00s)\n", out_tokens);
            return true;
        }
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(encode_mu_);
            if (cache_lookup(h1, h2, raw.size(), out_bf16, out_tokens)) {
                stbi_image_free(rgb);
                std::fprintf(stderr, "[mmproj] cache hit -> %d vision tokens (0.00s)\n", out_tokens);
                return true;
            }
            ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        }
        stbi_image_free(rgb);
        if (ok) cache_store(h1, h2, raw.size(), out_bf16, out_tokens);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err, uint64_t* out_hash = nullptr) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            uint64_t h1 = 0, h2 = 0;
            hash_image_bytes(raw.data(), raw.size(), h1, h2);
            if (out_hash) *out_hash = h1 ^ (h2 << 1);
            if (cache_lookup(h1, h2, raw.size(), out_bf16, out_tokens)) {
                std::fprintf(stderr, "[mmproj] cache hit -> %d vision tokens (0.00s)\n", out_tokens);
                return true;
            }
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(encode_mu_);
                ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            }
            stbi_image_free(rgb);
            if (ok) cache_store(h1, h2, raw.size(), out_bf16, out_tokens);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Image preparation as the Pixtral preprocessor config describes it (bicubic): cap the longest edge at image_size,
        // round to nearest, align UP to patch*merge, cubic convolution kernel with a=-0.75 and half-pixel centres, no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        const auto t_enc0 = std::chrono::steady_clock::now();
        // Patch embedding conv2d: [N, H] = patches[N, 3*ps*ps] @ patch_embd_[H, 3*ps*ps]^T
        const int patch_elems = 3 * ps * ps;
        std::vector<float> patches((size_t)N * patch_elems);
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = patches.data() + (size_t)(py * nw + px) * patch_elems;
                size_t wpos = 0;
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < ps; ++ky) {
                        const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                        std::memcpy(dst + wpos, im_row, (size_t)ps * sizeof(float));
                        wpos += (size_t)ps;
                    }
                }
            }
        }
        std::vector<float> x((size_t)N * H, 0.0f);
        run_cpu_gemm_nt(patches.data(), patch_embd_.data(), x.data(), N, H, patch_elems);
        patches.clear();
        patches.shrink_to_fit();
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Choose execution device:
        //   Cpu:  strictly 0 bytes VRAM (never touches CUDA runtime or cuBLAS).
        //   Gpu:  uses cuBLAS BF16/FP32 temporary scratch (0 permanent VRAM).
        //   Auto: uses GPU temporary scratch when comfortable free VRAM exists, otherwise CPU.
        bool use_gpu = (vision_mode_ != NcVisionMode::Cpu);
        bool use_bf16_tc = false;
        cudaStream_t vstream = nullptr;
        cublasHandle_t cublas = nullptr;
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;

        auto free_gpu_scratch = [&]() {
            if (vstream) cudaStreamSynchronize(vstream);
            if (d_w) { cudaFree(d_w); d_w = nullptr; }
            if (d_a) { cudaFree(d_a); d_a = nullptr; }
            if (d_b) { cudaFree(d_b); d_b = nullptr; }
            if (d_qh) { cudaFree(d_qh); d_qh = nullptr; }
            if (d_kh) { cudaFree(d_kh); d_kh = nullptr; }
            if (d_vh) { cudaFree(d_vh); d_vh = nullptr; }
            if (d_oh) { cudaFree(d_oh); d_oh = nullptr; }
            if (d_scores) { cudaFree(d_scores); d_scores = nullptr; }
            if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
            if (vstream) { cudaStreamDestroy(vstream); vstream = nullptr; }
        };

        if (use_gpu) {
            const cudaError_t dev_rc = cudaSetDevice(cuda_dev_);
            int cc_major = 8;
            if (dev_rc == cudaSuccess) {
                cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
                use_bf16_tc = (cc_major >= 8);
            }
            const size_t max_w_elems = (size_t)std::max(H, F) * std::max(H, std::max(F, cfg_.projection_dim));
            const size_t max_act_elems = (size_t)N * std::max(H, F);
            const size_t elem_sz = use_bf16_tc ? 2u : 4u;
            const size_t need_bytes = (max_w_elems + 2u * max_act_elems) * elem_sz +
                                      (4u * (size_t)N * H + (size_t)N * N) * sizeof(float);
            bool gpu_ready = (dev_rc == cudaSuccess);
            if (gpu_ready && vision_mode_ == NcVisionMode::Auto) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
                    free_b < need_bytes + (256ULL << 20)) {
                    gpu_ready = false;
                }
            }
            if (gpu_ready && cudaStreamCreateWithFlags(&vstream, cudaStreamNonBlocking) != cudaSuccess) {
                gpu_ready = false;
            }
            if (gpu_ready && (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
                              cublasSetStream(cublas, vstream) != CUBLAS_STATUS_SUCCESS)) {
                gpu_ready = false;
            }
            if (gpu_ready &&
                (cudaMalloc(&d_w, max_w_elems * elem_sz) != cudaSuccess ||
                 cudaMalloc(&d_a, max_act_elems * elem_sz) != cudaSuccess ||
                 cudaMalloc(&d_b, max_act_elems * elem_sz) != cudaSuccess ||
                 cudaMalloc(&d_qh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(&d_kh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(&d_vh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(&d_oh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(&d_scores, (size_t)N * N * sizeof(float)) != cudaSuccess)) {
                gpu_ready = false;
            }
            if (!gpu_ready) {
                free_gpu_scratch();
                cudaGetLastError();
                if (vision_mode_ == NcVisionMode::Gpu) {
                    err = "mmproj temporary CUDA alloc failed";
                    return false;
                }
                use_gpu = false;
            }
        }

        std::vector<uint16_t> wb_reuse, ab_reuse, bb_reuse;
        auto run_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            if (!use_gpu) {
                std::vector<float> wf;
                if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
                if ((int)wf.size() != out_d * in_d) {
                    err = "mmproj linear dim mismatch for " + tname;
                    return false;
                }
                out.resize((size_t)rows * out_d);
                run_cpu_gemm_nt(in.data(), wf.data(), out.data(), rows, out_d, in_d);
                return true;
            }
            float alpha = 1.0f, beta = 0.0f;
            if (use_bf16_tc) {
                // Stream native BF16 weights straight from GGUF without F32 round-trip.
                if (!gguf_.read_tensor_bf16(tname, wb_reuse, err)) return false;
                if ((int)wb_reuse.size() != out_d * in_d) {
                    err = "mmproj linear dim mismatch for " + tname;
                    return false;
                }
                ab_reuse.resize((size_t)rows * in_d);
                bb_reuse.resize((size_t)rows * out_d);
                for (size_t i = 0; i < ab_reuse.size(); ++i) ab_reuse[i] = nc_dq::f32_to_bf16_rn(in[i]);
                cudaMemcpyAsync(d_w, wb_reuse.data(), wb_reuse.size() * 2, cudaMemcpyHostToDevice, vstream);
                cudaMemcpyAsync(d_a, ab_reuse.data(), ab_reuse.size() * 2, cudaMemcpyHostToDevice, vstream);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_16BF, in_d,
                                                 d_a, CUDA_R_16BF, in_d, &beta,
                                                 d_b, CUDA_R_16BF, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                cudaMemcpyAsync(bb_reuse.data(), d_b, bb_reuse.size() * 2, cudaMemcpyDeviceToHost, vstream);
                cudaStreamSynchronize(vstream);
                out.resize(bb_reuse.size());
                for (size_t i = 0; i < bb_reuse.size(); ++i) {
                    uint32_t u = (uint32_t)bb_reuse[i] << 16;
                    std::memcpy(&out[i], &u, 4);
                }
            } else {
                std::vector<float> wf;
                if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
                if ((int)wf.size() != out_d * in_d) {
                    err = "mmproj linear dim mismatch for " + tname;
                    return false;
                }
                cudaMemcpyAsync(d_w, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice, vstream);
                cudaMemcpyAsync(d_a, in.data(), (size_t)rows * in_d * 4, cudaMemcpyHostToDevice, vstream);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_32F, in_d,
                                                 d_a, CUDA_R_32F, in_d, &beta,
                                                 d_b, CUDA_R_32F, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                out.resize((size_t)rows * out_d);
                cudaMemcpyAsync(out.data(), d_b, out.size() * 4, cudaMemcpyDeviceToHost, vstream);
                cudaStreamSynchronize(vstream);
            }
            return true;
        };

        const bool nat = cfg_.native_names;
        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = nat
                ? ("vision_encoder.transformer.layers." + std::to_string(bi))
                : ("v.blk." + std::to_string(bi));
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = run_linear(bp + (nat ? ".attention.wq.weight" : ".attn_q.weight"), hnorm, N, H, H, q) &&
                 run_linear(bp + (nat ? ".attention.wk.weight" : ".attn_k.weight"), hnorm, N, H, H, k) &&
                 run_linear(bp + (nat ? ".attention.wv.weight" : ".attn_v.weight"), hnorm, N, H, H, v);
            if (!ok) break;

            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            if (!use_gpu) {
                run_cpu_attn_mha(q.data(), k.data(), v.data(), attn_out.data(), N, n_heads, hd, inv_sqrt_d);
            } else {
                // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + CUDA softmax)
                std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    }
                }
                cudaMemcpyAsync(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice, vstream);
                cudaMemcpyAsync(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice, vstream);
                cudaMemcpyAsync(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice, vstream);
                float alpha = 1.0f, beta = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    const size_t hoff = (size_t)h * N * hd;
                    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 N, N, hd, &alpha,
                                 d_kh + hoff, CUDA_R_32F, hd,
                                 d_qh + hoff, CUDA_R_32F, hd, &beta,
                                 d_scores, CUDA_R_32F, N,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#ifdef __CUDACC__
                    k_mmproj_softmax_rows<<<N, 256, 0, vstream>>>(d_scores, N, inv_sqrt_d);
#else
                    std::vector<float> h_sc((size_t)N * N);
                    cudaMemcpyAsync(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost, vstream);
                    cudaStreamSynchronize(vstream);
                    for (int r = 0; r < N; ++r) {
                        float* rowp = h_sc.data() + (size_t)r * N;
                        float mx = -1e30f;
                        for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                        float se = 0.0f;
                        for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                        const float isum = 1.0f / std::max(se, 1e-12f);
                        for (int j = 0; j < N; ++j) rowp[j] *= isum;
                    }
                    cudaMemcpyAsync(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice, vstream);
#endif
                    cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 hd, N, N, &alpha,
                                 d_vh + hoff, CUDA_R_32F, hd,
                                 d_scores, CUDA_R_32F, N, &beta,
                                 d_oh + hoff, CUDA_R_32F, hd,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                cudaMemcpyAsync(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost, vstream);
                cudaStreamSynchronize(vstream);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                    }
                }
            }

            if (!run_linear(bp + (nat ? ".attention.wo.weight" : ".attn_out.weight"), attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = run_linear(bp + (nat ? ".feed_forward.w1.weight" : ".ffn_gate.weight"), hnorm, N, H, F, gate) &&
                 run_linear(bp + (nat ? ".feed_forward.w3.weight" : ".ffn_up.weight"), hnorm, N, H, F, up);
            if (!ok) break;
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            if (!run_linear(bp + (nat ? ".feed_forward.w2.weight" : ".ffn_down.weight"), ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            std::vector<float> cats((size_t)M * merge_in_dim);
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    float* cat = cats.data() + (size_t)(my * mw + mx) * merge_in_dim;
                    for (int c = 0; c < H; ++c) {
                        for (int dy = 0; dy < sm; ++dy) {
                            for (int dx = 0; dx < sm; ++dx) {
                                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                            }
                        }
                    }
                }
            }
            std::vector<float> merged((size_t)M * H, 0.0f);
            run_cpu_gemm_nt(cats.data(), mm_patch_merger_.data(), merged.data(), M, H, merge_in_dim);
            cats.clear();
            cats.shrink_to_fit();

            std::vector<float> p1, p2;
            ok = run_linear(nat ? "vision_language_adapter.w_in.weight" : "mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                if (cfg_.gelu_tanh_approx) {
                    for (float& v_i : p1) {
                        v_i = 0.5f * v_i * (1.0f + std::tanh(0.7978845608028654f * (v_i + 0.044715f * v_i * v_i * v_i)));
                    }
                } else {
                    for (float& v_i : p1) {
                        v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                    }
                }
                ok = run_linear(nat ? "vision_language_adapter.w_out.weight" : "mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_enc0).count();
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (dev=%s, %.2fs, rms=%.4f, nans=%d)\n",
                             dst_w, dst_h, nw, nh, out_tokens, use_gpu ? "gpu" : "cpu",
                             enc_s, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        free_gpu_scratch();
        return ok;
    }

private:
    void run_cpu_gemm_nt(const float* A, const float* B, float* C, int M, int N, int K) const noexcept {
        if (cpu_gemm_fn_) {
            cpu_gemm_fn_(A, B, C, M, N, K, cpu_threads_);
            return;
        }
        for (int m = 0; m < M; ++m) {
            const float* am = A + (size_t)m * K;
            float* cm = C + (size_t)m * N;
            for (int n = 0; n < N; ++n) {
                const float* bn = B + (size_t)n * K;
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)am[k] * bn[k];
                cm[n] = (float)acc;
            }
        }
    }

    void run_cpu_attn_mha(const float* Q, const float* K, const float* V, float* O,
                          int N, int n_heads, int hd, float scale) const noexcept {
        if (cpu_attn_fn_) {
            cpu_attn_fn_(Q, K, V, O, N, n_heads, hd, scale, cpu_threads_);
            return;
        }
        std::vector<float> scores((size_t)N);
        for (int h = 0; h < n_heads; ++h) {
            for (int qi = 0; qi < N; ++qi) {
                const float* qr = Q + ((size_t)qi * n_heads + h) * hd;
                float mx = -1e30f;
                for (int j = 0; j < N; ++j) {
                    const float* kj = K + ((size_t)j * n_heads + h) * hd;
                    float s = 0.0f;
                    for (int d = 0; d < hd; ++d) s += qr[d] * kj[d];
                    s *= scale;
                    scores[(size_t)j] = s;
                    if (s > mx) mx = s;
                }
                float se = 0.0f;
                for (int j = 0; j < N; ++j) { scores[(size_t)j] = std::exp(scores[(size_t)j] - mx); se += scores[(size_t)j]; }
                const float isum = 1.0f / std::max(se, 1e-12f);
                float* orow = O + ((size_t)qi * n_heads + h) * hd;
                std::memset(orow, 0, (size_t)hd * sizeof(float));
                for (int j = 0; j < N; ++j) {
                    const float p = scores[(size_t)j] * isum;
                    const float* vr = V + ((size_t)j * n_heads + h) * hd;
                    for (int d = 0; d < hd; ++d) orow[d] += p * vr[d];
                }
            }
        }
    }
    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

public:
    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

private:
    struct ImgCacheEntry {
        uint64_t h1 = 0, h2 = 0;
        size_t raw_bytes = 0;
        int tokens = 0;
        std::vector<uint16_t> bf16;
    };
    static constexpr size_t kMaxImgCacheEntries = 32;
    static constexpr size_t kMaxImgCacheBytes   = 512ULL << 20;

    bool cache_lookup(uint64_t h1, uint64_t h2, size_t raw_bytes,
                      std::vector<uint16_t>& out_bf16, int& out_tokens) const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (auto it = img_cache_.begin(); it != img_cache_.end(); ++it) {
            if (it->h1 == h1 && it->h2 == h2 && it->raw_bytes == raw_bytes) {
                out_bf16 = it->bf16;
                out_tokens = it->tokens;
                if (it != img_cache_.begin()) img_cache_.splice(img_cache_.begin(), img_cache_, it);
                return true;
            }
        }
        return false;
    }

    void cache_store(uint64_t h1, uint64_t h2, size_t raw_bytes,
                     const std::vector<uint16_t>& bf16, int tokens) const {
        const size_t eb = bf16.size() * sizeof(uint16_t);
        if (eb > kMaxImgCacheBytes) return;
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (auto it = img_cache_.begin(); it != img_cache_.end(); ++it) {
            if (it->h1 == h1 && it->h2 == h2 && it->raw_bytes == raw_bytes) {
                img_cache_.splice(img_cache_.begin(), img_cache_, it);
                return;
            }
        }
        while (!img_cache_.empty() &&
               (img_cache_.size() >= kMaxImgCacheEntries || img_cache_bytes_ + eb > kMaxImgCacheBytes)) {
            img_cache_bytes_ -= img_cache_.back().bf16.size() * sizeof(uint16_t);
            img_cache_.pop_back();
        }
        img_cache_.push_front(ImgCacheEntry{h1, h2, raw_bytes, tokens, bf16});
        img_cache_bytes_ += eb;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcVisionMode vision_mode_ = NcVisionMode::Auto;
    int cpu_threads_ = 0;
    NcMmprojCpuGemmFn cpu_gemm_fn_ = nullptr;
    NcMmprojCpuAttnFn cpu_attn_fn_ = nullptr;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
    mutable std::mutex cache_mu_;
    mutable std::mutex encode_mu_;
    mutable std::list<ImgCacheEntry> img_cache_;
    mutable size_t img_cache_bytes_ = 0;
};

} // namespace strata::nemochonk
