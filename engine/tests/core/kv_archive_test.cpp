// SPDX-License-Identifier: MIT
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "strata/core/conversation_cache.hpp"
#include "tundra/kv_archive/slab.hpp"
#include <cassert>
#include <cstring>

using namespace strata::core;
namespace kv = tundra::kv_archive;

static std::shared_ptr<void> buffer(size_t n) {
    return std::shared_ptr<void>(new uint8_t[n], [](void* p) { delete[] static_cast<uint8_t*>(p); });
}

static SavedConversation snapshot(int id) {
    SavedConversation image;
    image.live.ids = {id, 2, 3};
    image.live.gdn.resize(32, 7);
    image.kv.emplace_back();
    kv::Capture capture(buffer(32), 32);
    auto& layer = image.kv.front();
    layer.k.resize(13, id);
    layer.v.resize(19, id + 1);
    bool refused = false;
    try { capture.take(1); } catch (const std::bad_alloc&) { refused = true; }
    assert(refused);
    return image;
}

int main() {
    {
        ConversationCache cache(1 << 20, 2);
        cache.set_gdsf(false);
        for (int i : {11, 22, 33}) {
            bool accepted = cache.put(snapshot(i));
            assert(accepted);
        }
        auto find = [&](int id) { return cache.best(std::vector<int32_t>{id, 2, 3, 4}, {}, true); };
        assert(cache.evictions() == 1 && !find(11).tokens && find(22).tokens == 3);
        auto& layer = cache.find(find(33).serial)->kv.front();
        auto* first = static_cast<const uint8_t*>(nullptr);
        layer.k.visit(0, 1, [&](const uint8_t* p, size_t, size_t) { first = p; return true; });
        auto stage = buffer(32);
        int copies = 0;
        {
            kv::Restore restore;
            bool ok = restore.start(first, stage, [&](void* dst, const void* src, size_t n) {
                ++copies;
                std::memcpy(dst, src, n);
                return true;
            });
            assert(ok && copies == 1 && kv::Restore::source(first, 13) == stage.get());
            assert(kv::Restore::source(first, 33) == first);
            auto* bytes = static_cast<const uint8_t*>(stage.get());
            for (int i = 0; i < 32; ++i) assert(bytes[i] == (i < 13 ? 33 : 34));
        }
        assert(kv::Restore::source(first, 1) == first);
        kv::Restore failed;
        bool ok = failed.start(first, stage, [](void*, const void*, size_t) { return false; });
        assert(!ok && kv::Restore::source(first, 1) == first);
    }
    assert(kv::live == 0);
}
