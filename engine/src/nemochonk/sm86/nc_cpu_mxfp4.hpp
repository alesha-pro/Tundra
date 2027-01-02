// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX2+FMA / ARM64 NEON / scalar MXFP4 + Strata S_K CPU expert engine.
#pragma once

#include "strata/quant/sk_codecs.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K  = 3, // Strata S2_K (70  B / 256w, fwht64)
};

// A grouped CPU expert job: ONE expert evaluated across `count` (1..8) tokens in one pass over weight bytes!
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1 or S_K w1 bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales (null for S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2 (row-major or W2ColBlockMXFP4) or S_K w2 bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales (null for S_K or w2_col_blocked)
    bool w2_col_blocked = false;         // true when w2_packed uses 2176B W2ColBlockMXFP4 layout
    int expert_id = -1;                  // 0..num_experts-1 for optional CPU MoE LoRA
    int count = 0;                       // 1..8 tokens hitting this expert
    int token_idx[8] = {};
    float weight[8]  = {};
};

// Optional host-side 3D MoE LoRA callbacks (null when inactive -> zero overhead).
struct CpuLoraMoeView {
    const void* ctx = nullptr;
    void (*apply_up)(const void* ctx, int expert_id, const float* x, int n_in, float* y, int n_out) = nullptr;
    void (*apply_down)(const void* ctx, int expert_id, const float* x, int n_in, float* y, int n_out) = nullptr;
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
};

// Active CPU MXFP4 ISA name ("avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;

struct CpuQ8 {
    int8_t q[32];
    float scale;
};
#if defined(NC_HAVE_AVX2_TU)
void pack_cpu_q8(const float*, CpuQ8*, int) noexcept;
void dot_cpu_q8(const uint8_t*, const uint8_t*, const CpuQ8* const*, int, int, float*) noexcept;
void dot_cpu_q8_4rows(const uint8_t*, size_t, const uint8_t*, size_t, const CpuQ8*, int, float[4]) noexcept;
#endif

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(int num_threads = 0, bool stable = false, bool q8 = false);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }

    // Fast grouped execution (1..8 tokens per expert read): supports MXFP4 + S4_K + S3_K + S2_K!
    // latent_in_all: [n_tokens, latent_dim] FP32
    // out_accum:     [n_tokens, latent_dim] FP32 (caller zeroes before call)
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale,
                    const CpuLoraMoeView* lora = nullptr);

    // Zero-syscall async dispatch on persistent coordinator thread (avoids pthread_create per MoE layer)
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale,
                            const CpuLoraMoeView* lora = nullptr);
    void wait_groups_async();

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    // Wakes the threads that wait for a job. They look for one for about a second, then sleep. That is longer than any
    // pause inside an answer, so nobody has to wake up in the middle of one.
    struct Bell {
        void ring();
        uint64_t wait(uint64_t seen);   // returns the next epoch
        alignas(64) std::atomic<uint64_t> epoch{0};
        std::atomic<int> sleeping{0};
        std::mutex mutex;
        std::condition_variable wake;
    };
    void worker_loop(int tid);
    void async_loop();
    bool run_async();
    void run_single_range(int tid);

    int num_threads_ = 1;
    bool stable_ = false;
    bool q8_ = false, use_q8_ = false;
    std::vector<CpuQ8> q8_input_, q8_inter_;
    std::vector<float> partial_;
    bool use_avx2_ = false;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    Bell work_;
    std::atomic<int> inside_{1};   // twice the threads at work, plus 1 while the job is closed

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    int cur_slices_ = 1;
    float cur_clamp_ = 16.0f;
    CpuLoraMoeView cur_lora_{};
    bool cur_lora_active_ = false;

    // Pre-transformed Q8_1_G64 fwht64 activations for S_K experts [n_tokens * (latent_dim/64)]
    bool has_sk_groups_ = false;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<int> grp_inter_off_; // starting slot in inter_buf_ per group
    std::vector<float> inter_buf_;   // [total_group_toks * inter_dim]
    std::vector<float> tls_out_;     // [num_threads * n_tokens * latent_dim]
    std::vector<uint8_t> tls_used_;  // the threads that wrote to it in this job
    std::atomic<int> phase_{0};
    alignas(64) std::atomic<int> next_work_{0};

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    Bell async_;
    std::atomic<bool> async_done_{true};
    std::atomic<bool> async_free_{false};   // nobody has started the job yet
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
    CpuLoraMoeView async_lora_{};
    bool async_lora_active_ = false;
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K);

// Internal AVX2+FMA TU entry points (ONLY called when nc_cpu_has_avx2() is true; zero static initializers)
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
// Accumulate sparse-column W2ColBlockMXFP4 for one 32-col chunk (nr_cnt = H/128 blocks of 2176B each).
// h_weighted[m][c] = clamped_relu2(w1_out[m][c]) * router_weight[m], nz_mask has bit c set iff any m nonzero.
void nc_mxfp4_w2col_chunk_avx2_impl(const uint8_t* w2_chunk_blocks, uint32_t nz_mask,
                                    const float h_weighted[8][32], int cnt, int H,
                                    float* const* out_ptrs) noexcept;
#endif

}  // namespace strata::nemochonk
