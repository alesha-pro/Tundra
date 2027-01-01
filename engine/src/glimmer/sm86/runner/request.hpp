#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace glimmer {
struct Options {
    bool stream=false, feedback=false, reuse=true;
    double temperature=0, top_p=1, min_p=0;
    int top_k=0, image_rows=0;
    bool has_cvec_enabled=false, cvec_enabled=true;
    bool has_cvec_scale=false;
    float cvec_scale=2.5f;
    bool has_cvec_start=false;
    int cvec_start=1024;
    bool has_cvec_gate=false;
    std::string cvec_gate="think";
    bool has_cvec_deadline=false;
    int cvec_deadline=0;
    bool has_req_id=false;
    std::string req_id;
    uint64_t seed=0;
    std::vector<uint16_t> image;
    std::mt19937_64 rng;
    int sample(const std::vector<float>& logits);
};
bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens,Options* options=nullptr);
bool extract_req_id_json(const std::string& line,std::string& out_req_id) noexcept;

enum class PagedKvAdmission {
    Admit,
    Wait,
    Reject
};

inline int paged_kv_required_pages(int prompt_len, int max_tokens, int page_tokens = 512) noexcept {
    const int p = prompt_len > 1 ? prompt_len : 1;
    const int extra = max_tokens > 1 ? (max_tokens - 1) : 0;
    return (p + extra + page_tokens - 1) / page_tokens;
}

inline PagedKvAdmission classify_paged_kv_admission(
    int pool_pages, int available_pages, int reserved_unallocated,
    bool any_active, int req_need_pages) noexcept {
    if (req_need_pages <= 0 || req_need_pages > pool_pages) {
        return PagedKvAdmission::Reject;
    }
    const int resv = reserved_unallocated > 0 ? reserved_unallocated : 0;
    if (available_pages - resv < req_need_pages) {
        return any_active ? PagedKvAdmission::Wait : PagedKvAdmission::Reject;
    }
    return PagedKvAdmission::Admit;
}

inline constexpr std::size_t kMultiSlotCudaOverheadBytes = 768ULL << 20;
inline constexpr std::size_t kMultiSlotTpPeerBytes = 84ULL << 20;
inline constexpr std::size_t kMultiSlotFastPrefillFixedBytes =
    ((136ULL + 6ULL + 8ULL) << 20) + 2560ULL * sizeof(uint32_t);

struct MultiSlotRankVramLedger {
    std::size_t arena_bytes = 0;
    std::size_t fast_fixed_bytes = 0;
    std::size_t lora_bytes = 0;
    std::size_t tp_peer_bytes = 0;
    std::size_t cuda_overhead_bytes = kMultiSlotCudaOverheadBytes;

    constexpr std::size_t total_used() const noexcept {
        return arena_bytes + fast_fixed_bytes + lora_bytes + tp_peer_bytes + cuda_overhead_bytes;
    }

    constexpr std::size_t min_required_bytes(int min_pages, std::size_t page_bytes) const noexcept {
        const std::size_t mp = min_pages > 0 ? static_cast<std::size_t>(min_pages) : 0u;
        return total_used() + mp * page_bytes;
    }

    constexpr std::size_t budget_headroom(std::size_t vram_budget_bytes) const noexcept {
        const std::size_t used = total_used();
        return (vram_budget_bytes > used) ? (vram_budget_bytes - used) : 0u;
    }

    constexpr std::size_t effective_headroom(std::size_t phys_avail_bytes,
                                             std::size_t vram_budget_bytes) const noexcept {
        const std::size_t phys_reserve =
            (vram_budget_bytes > 0u) ? (256ULL << 20) : (512ULL << 20);
        const std::size_t phys_free =
            (phys_avail_bytes > phys_reserve) ? (phys_avail_bytes - phys_reserve) : 0u;
        if (vram_budget_bytes > 0u) {
            const std::size_t bud_free = budget_headroom(vram_budget_bytes);
            return phys_free < bud_free ? phys_free : bud_free;
        }
        return phys_free;
    }
};
}
