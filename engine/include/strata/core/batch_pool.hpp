// SPDX-License-Identifier: MIT
#pragma once

#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/gdn_wide.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/prefill.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <new>

namespace strata::core {

// One owner per serving device. Only the scheduler submits work. A stream
// drain precedes switching between mixed prefill and decode, and precedes
// recycling a slot or its host descriptor.
struct BatchPool {
    static constexpr int rows = kernels::kBatchStepMaxRows;
    struct Packet {
        kernels::BatchStepDesc step;
        kernels::SamplerSlotDesc sampling[rows];
        kernels::CommitDesc commits[rows];
        uint32_t epochs[rows];
        int32_t accepted[rows];
    };
    static_assert(sizeof(Packet) <= kernels::kBatchStepMaxH2dBytes);

    kernels::GdnPoolDesc gdn{};
    kernels::SlotSidecarPoolDesc side{};
    std::vector<kernels::PagedKvLayerDesc> layers;
    prefill::PackedFrost frost{};
    int32_t* tables = nullptr;
    int32_t* tokens = nullptr;
    int32_t* history = nullptr;
    uint32_t* error = nullptr;
    uint32_t* host_error = nullptr;
    uint32_t* mapped_error = nullptr;
    kernels::PagedKvLayerDesc* device_layers = nullptr;
    Packet* host = nullptr;
    Packet* device = nullptr;
    Packet* current = nullptr;
    void* list = nullptr;
    void* scratch = nullptr;
    uint64_t cache_bytes = 0;
    uint32_t serial = 0;
    bool replay = false, hybrid = false;
    float* snapshot = nullptr;
    uint32_t* armed = nullptr;
    int snapshot_slots = 0;
    int wide_at = 9;
    uint64_t passes[6]{}, captures = 0, replays = 0, hybrids = 0, mixed = 0;
    static constexpr int history_capacity = 4096;
    std::vector<void*> allocations;

    BatchPool() = default;
    BatchPool(const BatchPool&) = delete;
    BatchPool& operator=(const BatchPool&) = delete;
    ~BatchPool() {
        if (serial) std::fprintf(stderr, "batch pool: captures=%llu steps=%llu,%llu,%llu,%llu,%llu,%llu replay=%llu hybrid=%llu mixed=%llu\n",
            (unsigned long long)captures, (unsigned long long)passes[0], (unsigned long long)passes[1],
            (unsigned long long)passes[2], (unsigned long long)passes[3], (unsigned long long)passes[4],
            (unsigned long long)passes[5], (unsigned long long)replays, (unsigned long long)hybrids, (unsigned long long)mixed);
        for (auto* p : allocations) cudaFree(p);
        if (host) cudaFreeHost(host);
        if (host_error) cudaFreeHost(host_error);
    }

    template<class T> bool alloc(T*& p, size_t count) {
        void* ptr = nullptr;
        if (!count || count > SIZE_MAX / sizeof(T) || cudaMalloc(&ptr, count * sizeof(T)) != cudaSuccess) return false;
        allocations.push_back(ptr);
        p = static_cast<T*>(ptr);
        return true;
    }

    bool init(const ModelGeometry& g, const SharedKvArena& a, int count, int64_t pages,
              const prefill::PackedFrost& ops, int draft_slots) {
        using namespace kernels;
        if (count < 2 || count > rows || pages < 1 || pages > INT32_MAX || a.total_pages > INT32_MAX ||
            !a.idx_pooled_enabled || a.qsa_ord0 || a.n_qsa_layers != g.n_qsa_layers() ||
            a.kv_format != kKvInt8 || a.kv_rot || g.ssm_state_size != 128 || g.ssm_d_conv != 4 ||
            g.idx_key_dim != 128 || g.idx_block != 4 || g.idx_q_heads != 4 || !ops.scratch_bytes) return false;
        frost = ops;
        const int nq = int(g.n_qsa_layers());
        const uint64_t state = g.ssm_state_size * g.ssm_state_size * g.ssm_v_heads;
        const uint64_t stride = state + 3 * g.ssm_conv_channels;
        const uint64_t slot = stride * g.n_gdn_layers();
        gdn = {nullptr, slot, stride, state, count, int(g.n_gdn_layers()), int(g.ssm_conv_channels),
               int(g.ssm_k_heads), int(g.ssm_v_heads), 0, slot * count};
        side = {nullptr, nullptr, nullptr, nullptr, NG_HIST * NG_HC_DIM, 384u * nq, 128u * nq,
                uint32_t(nq), NG_HC_DIM, 384, 128, 1, count, NG_HIST, nq, 0};
        uint8_t *work = nullptr, *tmp = nullptr;
        if (!alloc(gdn.base, gdn.total_floats) || !gdn.valid() ||
            !alloc(side.ple_hist_base, count * side.ple_slot_stride_floats) ||
            !alloc(side.idx_tail_base, count * side.idx_tail_slot_stride) ||
            !alloc(side.idx_dead_base, count * side.idx_dead_slot_stride) ||
            !alloc(side.idx_block_pos_base, count * side.idx_block_pos_slot_stride) || !side.valid() ||
            !alloc(tables, count * pages) || !alloc(device_layers, nq) ||
            !alloc(device, 2) || !alloc(tokens, count * rows) || !alloc(history, count * (history_capacity + rows)) ||
            !alloc(error, 1) || !alloc(work, frost_worklist_bytes(rows)) ||
            !alloc(tmp, ops.scratch_bytes(rows * 8)) ||
            cudaHostAlloc(&host, 2 * sizeof(Packet), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&host_error, sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&mapped_error, host_error, 0) != cudaSuccess) return false;
        list = work;
        scratch = tmp;
        snapshot_slots = std::min(count, draft_slots);
        if (snapshot_slots && (!alloc(snapshot, gdn_self_commit_snapshot_floats(gdn, snapshot_slots, gdn.n_gdn_layers)) ||
                               !alloc(armed, 1))) return false;
        for (const auto& v : a.layers) {
            PagedKvLayerDesc d{v.k_q, v.v_q, v.k_scale, v.v_scale, tables, count, int(pages), int(a.total_pages),
                                int(a.page_size), int(a.n_head_kv), int(a.head_dim), kBatchKvInt8,
                                a.page_size == 16 ? kPagedKvFlagV2 : kPagedKvFlagNone, 0};
            if (!d.valid()) return false;
            layers.push_back(d);
        }
        return int(layers.size()) == nq &&
               cudaMemcpy(device_layers, layers.data(), nq * sizeof(*device_layers), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemset(tables, 0xff, count * pages * sizeof(*tables)) == cudaSuccess;
    }

    bool bind(SessionState& s, int b) {
        if (!s.shared_kv || s.shared_kv->max_pages != layers.front().page_table_stride ||
            s.qsa_alloc != int(layers.size()) || s.gdn_alloc != gdn.n_gdn_layers || s.qsa_ord0 || s.gdn_ord0 ||
            s.gdn_state != gdn.layer_state(b, 0)) return false;
        auto& binding = *s.shared_kv;
        binding.batch = this;
        binding.batch_slot = b;
        binding.dev_page_table = tables + b * binding.max_pages;
        s.ple_hist = side.ple_hist_base + b * side.ple_slot_stride_floats;
        for (int l = 0; l < s.qsa_alloc; ++l) {
            auto& q = s.qsa_states[l];
            if (!q.idx_pooled_shared || q.k_q != layers[l].k_pool || q.kv_mode || q.host.present()) return false;
            q.page_table = binding.dev_page_table;
            q.map.page_table = q.page_table;
            q.idx_tail = side.idx_tail_base + b * side.idx_tail_slot_stride + l * side.idx_tail_layer_stride;
            q.idx_dead = side.idx_dead_base + b * side.idx_dead_slot_stride + l * side.idx_dead_layer_stride;
            q.idx_block_pos = side.idx_block_pos_base + b * side.idx_block_pos_slot_stride + l;
        }
        return true;
    }

    // The front image has one stable graph address. Two pinned images
    // alternate, with the back device image staging each publication.
    bool begin(const int* slots, const int64_t* pos, int n, int bucket, const kernels::QsaShapes& shape,
               bool is_mixed, std::string& err) {
        using namespace kernels;
        if (n < 1 || n > bucket || !batch_is_valid_bucket(bucket)) { err = "invalid batch width"; return false; }
        if (++serial == 0) ++serial;
        current = new (host + (serial & 1)) Packet{};
        auto& d = current->step;
        d.step_epoch = serial;
        d.step_flags = is_mixed ? kBatchStepFlagMixedPrefill : kBatchStepFlagNone;
        d.t_bucket = bucket;
        d.num_rows = n;
        d.n_qsa_layers = int(layers.size());
        d.dev_err = error;
        d.host_err = mapped_error;
        d.slot_epochs_dev = device->epochs;
        d.kv_layers = device_layers;
        d.samplers = device->sampling;
        d.commits = device->commits;
        d.gdn_pool = gdn;
        d.sidecar_pool = side;
        *host_error = 0;
        bool self = false;
        replay = false;
        for (int i = 0; i < n;) {
            const int first = i, b = slots[i];
            if (!gdn.valid_slot(b)) { err = "invalid state slot"; return false; }
            do {
                if (pos[i] < 0 || pos[i] >= INT32_MAX) { err = "invalid batch position"; return false; }
                int32_t step[kStepCount];
                qsa_step_fill(step, pos[i], shape);
                d.rows[i] = {d.num_runs, int32_t(pos[i]), step[kStepWidth], 1};
                ++i;
            } while (i < n && slots[i] == b);
            auto& r = d.runs[d.num_runs++];
            r = {first, i - first, b, serial, i - first, kRunFlagValid, nullptr};
            current->epochs[b] = serial;
            current->accepted[b] = r.row_count;
            auto& c = current->commits[b];
            c = {device->accepted + b, tokens + b * rows, nullptr, device->epochs + b, rows, 0, b, kCommitFlagValid};
            if (r.row_count == 1) {
                self = true;
                r.self_commit_flag |= kRunFlagSelfCommit | kRunFlagSkipReplay;
                c.flags |= kCommitFlagSelfCommit;
            } else {
                replay = true;
                r.self_commit_flag |= kRunFlagUseKeepPtr;
                r.keep_dev = c.accepted_keep_dev;
            }
        }
        hybrid = self && replay;
        if (batch_step_desc_validate_structure(d, gdn.max_slots) || (hybrid && d.num_runs > snapshot_slots)) {
            err = "invalid batch descriptor or insufficient replay space";
            return false;
        }
        if (is_mixed) ++mixed;
        else {
            int ix = 0;
            for (int v = bucket; v > 1; v >>= 1) ++ix;
            ++passes[ix];
            replays += replay;
            hybrids += hybrid;
        }
        return true;
    }

    bool upload(cudaStream_t cs, std::string& err) {
        if (cudaMemsetAsync(error, 0, sizeof(*error), cs) != cudaSuccess ||
            cudaMemcpyAsync(device + 1, current, sizeof(Packet), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(device, device + 1, sizeof(Packet), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "batch descriptor upload failed";
            return false;
        }
        return true;
    }

    bool check(cudaStream_t cs, std::string& err) {
        uint32_t code = 0;
        if (cudaMemcpyAsync(&code, error, sizeof(code), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) { err = "batch status transfer failed"; return false; }
        if (code || *host_error) { err = "batch device fault " + std::to_string(code ? code : *host_error); return false; }
        return true;
    }
};
} // namespace strata::core
