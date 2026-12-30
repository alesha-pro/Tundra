// SPDX-License-Identifier: MIT
// Slab storage inspired by QEngine f5d940ad (Copyright (c) 2026 Krzysztof Jagus, MIT, notices/QENGINE-BPX03-MIT.txt).
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <utility>

namespace tundra::kv_archive {
// ConversationCache owns matching, LRU eviction and the byte budget. Its
// segmented buffers can move independently (retained prefixes, staged saves).
// Each segment therefore holds a lease on its snapshot's backing allocation.
struct Slab {
    std::shared_ptr<void> data;
    size_t bytes{}, used{};
    bool contains(const void* p, size_t n) const noexcept {
        const auto at = reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(data.get());
        return at < bytes && n <= bytes - at;
    }
};

struct Leases {
    std::mutex mutex;
    std::map<const void*, std::shared_ptr<Slab>> owners;
    static Leases& get() {
        static auto* table = new Leases;
        return *table;
    }
};
inline std::atomic<size_t> live{0};
inline size_t budget = 0; // set once, before worker startup

struct Capture {
    static inline thread_local Capture* current = nullptr;
    std::shared_ptr<Slab> slab;
    Capture* previous = current;
    explicit Capture(std::shared_ptr<void> data, size_t bytes) {
        if (data && bytes) {
            slab = std::make_shared<Slab>(Slab{std::move(data), bytes, 0});
            current = this;
        }
    }
    Capture(const Capture&) = delete;
    ~Capture() { current = previous; }
    void* take(size_t n) {
        if (!n || n > slab->bytes - slab->used) throw std::bad_alloc();
        auto* p = static_cast<uint8_t*>(slab->data.get()) + slab->used;
        auto& table = Leases::get();
        std::lock_guard<std::mutex> hold(table.mutex);
        table.owners.emplace(p, slab);
        ++live;
        slab->used += n;
        return p;
    }
};

inline std::shared_ptr<Slab> owner(const void* p, bool release = false) {
    if (!live.load(std::memory_order_relaxed)) return {};
    auto& table = Leases::get();
    std::lock_guard<std::mutex> hold(table.mutex);
    auto it = table.owners.find(p);
    if (it == table.owners.end()) return {};
    auto result = it->second;
    if (release) {
        table.owners.erase(it);
        --live;
    }
    return result;
}

// A restore keeps the original buffers intact. Redirect only reads within
// this particular slab; checkpoints and other images retain their own path.
struct Restore {
    static inline thread_local Restore* current = nullptr;
    std::shared_ptr<Slab> slab;
    std::shared_ptr<void> stage;
    Restore* previous = current;
    Restore() = default;
    Restore(const Restore&) = delete;
    ~Restore() { current = previous; }
    template<class Copy>
    bool start(const void* first, std::shared_ptr<void> device, Copy copy) {
        slab = owner(first);
        if (!slab || !device || slab->used != slab->bytes) return false;
        stage = std::move(device);
        if (!copy(stage.get(), slab->data.get(), slab->bytes)) return false;
        current = this;
        return true;
    }
    static const void* source(const void* p, size_t bytes) {
        if (!current || !current->slab->contains(p, bytes)) return p;
        auto offset = reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(current->slab->data.get());
        return static_cast<const uint8_t*>(current->stage.get()) + offset;
    }
};
} // namespace tundra::kv_archive
