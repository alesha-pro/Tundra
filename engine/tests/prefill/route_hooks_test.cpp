// tests/prefill/route_hooks_test.cpp - standalone CPU unit tests for the routing research hooks (route_hooks.hpp):
// the start-up rule, the override file reader on damaged files, the position counter across two requests of one process
// and the check when the engine ends, records inside a chunk or of another length, and the STRATA_DBG_FEAT writer when the
// file cannot be written.  No GPU and no model: synthetic files in the temporary directory.
#include "strata/prefill/route_hooks.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace rh = strata::prefill::route_hooks;
namespace fs = std::filesystem;

int g_fails = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, line, expr);
        ++g_fails;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

constexpr int32_t kLayers = 4, kExperts = 16, kK = 2;

struct Rec {
    int32_t layer, pos, T;
    std::vector<int32_t> ids;
    std::vector<float> w;
};

Rec rec(int32_t layer, int32_t pos, int32_t T) {
    Rec r{layer, pos, T, std::vector<int32_t>((size_t) T * kK), std::vector<float>((size_t) T * kK)};
    for (size_t i = 0; i < r.ids.size(); ++i) {
        r.ids[i] = (int32_t) ((i * 7 + (size_t) layer) % kExperts);
        r.w[i] = 0.5f;
    }
    return r;
}

std::vector<char> bytes(const std::vector<Rec>& recs) {
    std::vector<char> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const char*) p, (const char*) p + n); };
    for (const Rec& r : recs) {
        const int32_t h[3] = {r.layer, r.pos, r.T};
        put(h, sizeof h);
        put(r.ids.data(), r.ids.size() * 4);
        put(r.w.data(), r.w.size() * 4);
    }
    return b;
}

fs::path temp_file(const char* name, const std::vector<char>& b) {
    const fs::path p = fs::temp_directory_path() / (std::string("strata_route_hooks_test_") + name);
    std::FILE* f = std::fopen(p.string().c_str(), "wb");
    if (f != nullptr) {
        if (!b.empty()) std::fwrite(b.data(), 1, b.size(), f);
        std::fclose(f);
    }
    return p;
}

// What open() says about a file with these bytes ("" when it is taken).
std::string rejected(const char* name, const std::vector<char>& b) {
    const fs::path p = temp_file(name, b);
    rh::State st;
    st.open(p.string().c_str(), kLayers, kExperts, kK);
    fs::remove(p);
    return st.rejected();
}

void test_mode_conflict() {
    // no hook: every mode is fine
    CHECK(rh::mode_conflict(false, false, true, 4, 6, 64).empty());
    // a hook in a single run (the short reads are a --serve path) or in --serve with the prompt cache and the short reads off: fine
    CHECK(rh::mode_conflict(true, false, false, 0, 6, 64).empty());
    CHECK(rh::mode_conflict(false, true, true, 0, 0, 0).empty());
    CHECK(rh::mode_conflict(true, true, true, 0, 0, 0).empty());
    // --batch/--slots from 1 (the slots path runs from 1), with either hook or both
    CHECK(rh::mode_conflict(false, true, false, 1, 0, 0) ==
          "STRATA_DBG_ROUTE_OVERRIDE: the routing research hooks count positions once per process and do not run with --batch/--slots");
    CHECK(rh::mode_conflict(true, false, true, 2, 0, 0) ==
          "STRATA_DBG_FEAT: the routing research hooks count positions once per process and do not run with --batch/--slots");
    CHECK(rh::mode_conflict(true, true, true, 4, 6, 64) ==
          "STRATA_DBG_FEAT and STRATA_DBG_ROUTE_OVERRIDE: the routing research hooks count positions once per process and do not run with --batch/--slots");
    // --serve with the prompt cache on
    CHECK(rh::mode_conflict(false, true, true, 0, 6, 0) ==
          "STRATA_DBG_ROUTE_OVERRIDE: the routing research hooks need --prompt-cache 0 with --serve (a cached prefix skips the "
          "prefill, and its positions would not be counted)");
    CHECK(rh::mode_conflict(true, false, true, 0, 1, 64) ==
          "STRATA_DBG_FEAT: the routing research hooks need --prompt-cache 0 with --serve (a cached prefix skips the prefill, and "
          "its positions would not be counted)");
    // --serve with the prompt cache off and the short reads on (64 is the default)
    CHECK(rh::mode_conflict(true, false, true, 0, 0, 64) ==
          "STRATA_DBG_FEAT: the routing research hooks need --short-read 0 with --serve (a short part of a prompt is read through "
          "the verify windows, not the prefill, and its positions would not be counted)");
    CHECK(rh::mode_conflict(false, true, true, 0, 0, 1) ==
          "STRATA_DBG_ROUTE_OVERRIDE: the routing research hooks need --short-read 0 with --serve (a short part of a prompt is read "
          "through the verify windows, not the prefill, and its positions would not be counted)");
}

void test_damaged_files() {
    const std::vector<char> good = bytes({rec(0, 0, 3), rec(1, 0, 3)});
    CHECK(rejected("good", good).empty());

    // missing file
    {
        const fs::path p = fs::temp_directory_path() / "strata_route_hooks_test_missing";
        fs::remove(p);
        rh::State st;
        st.open(p.string().c_str(), kLayers, kExperts, kK);
        CHECK(st.rejected() == "the file cannot be read");
        std::string err, summary;
        CHECK(!st.done(err, summary));
        CHECK(err == "STRATA_DBG_ROUTE_OVERRIDE: the file was rejected");
    }
    CHECK(rejected("empty", {}) == "no records");
    // cut inside a header, inside the ids, inside the weights
    CHECK(rejected("cut_header", std::vector<char>(good.begin(), good.end() - (std::ptrdiff_t) (good.size() / 2 - 5))) ==
          "the last record is cut short");
    {
        std::vector<char> b = bytes({rec(0, 0, 3)});
        b.resize(12 + 5);
        CHECK(rejected("cut_ids", b) == "the last record is cut short (a STRATA_DBG_FEAT dump has another format)");
        b = bytes({rec(0, 0, 3)});
        b.pop_back();
        CHECK(rejected("cut_weights", b) == "the last record is cut short (a STRATA_DBG_FEAT dump has another format)");
    }
    CHECK(rejected("bad_layer", bytes({rec(kLayers, 0, 3)})) ==
          "a record with an impossible layer, position or length (a STRATA_DBG_FEAT dump has another format)");
    CHECK(rejected("bad_pos", bytes({rec(0, -1, 3)})) ==
          "a record with an impossible layer, position or length (a STRATA_DBG_FEAT dump has another format)");
    {
        std::vector<char> b = bytes({rec(0, 0, 3)});
        const int32_t zero = 0;
        std::memcpy(b.data() + 8, &zero, 4);   // T = 0
        CHECK(rejected("bad_len", b) == "a record with an impossible layer, position or length (a STRATA_DBG_FEAT dump has another format)");
    }
    {
        Rec r = rec(0, 0, 3);
        r.ids[4] = kExperts;
        CHECK(rejected("bad_expert", bytes({r})) == "an expert this model does not have (a STRATA_DBG_FEAT dump has another format)");
        r = rec(0, 0, 3);
        r.ids[0] = -1;
        CHECK(rejected("neg_expert", bytes({r})) == "an expert this model does not have (a STRATA_DBG_FEAT dump has another format)");
        r = rec(0, 0, 3);
        r.w[1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(rejected("nan", bytes({r})) == "a weight that is not finite");
        r = rec(0, 0, 3);
        r.w[5] = std::numeric_limits<float>::infinity();
        CHECK(rejected("inf", bytes({r})) == "a weight that is not finite");
    }
    CHECK(rejected("dup", bytes({rec(0, 0, 3), rec(0, 0, 3)})) == "two records for one layer and position");
    // a rejected file leaves no records behind
    {
        const fs::path p = temp_file("dup2", bytes({rec(1, 0, 3), rec(1, 0, 3)}));
        rh::State st;
        st.open(p.string().c_str(), kLayers, kExperts, kK);
        CHECK(st.records() == 0);
        fs::remove(p);
    }
}

// One request of a prompt cut into chunks of these lengths, through every layer; the records it applies.
int request(rh::State& st, const std::vector<int64_t>& chunks, std::string* err = nullptr) {
    int used = 0;
    for (int64_t T : chunks)
        for (int32_t l = 0; l < kLayers; ++l) {
            const rh::State::Chunk c = st.next(l, T);
            if (!c.err.empty()) {
                if (err != nullptr && err->empty()) *err = c.err;
                continue;
            }
            if (c.record != nullptr) {
                st.applied();
                ++used;
            }
        }
    return used;
}

void test_two_requests() {
    // a file made for two requests to one --serve process (5 tokens, then 3): the second request starts at position 5
    {
        std::vector<Rec> recs;
        for (int32_t l = 0; l < kLayers; ++l) recs.push_back(rec(l, 0, 5));
        for (int32_t l = 0; l < kLayers; ++l) recs.push_back(rec(l, 5, 3));
        const fs::path p = temp_file("two", bytes(recs));
        rh::State st;
        CHECK(st.open(p.string().c_str(), kLayers, kExperts, kK));
        CHECK(!st.open(p.string().c_str(), kLayers, kExperts, kK));   // the first chunk opens it, later ones do nothing
        CHECK(st.rejected().empty());
        CHECK(request(st, {5}) == kLayers);
        CHECK(st.report() == "4 records applied by this prefill, 4 of 8 in all");
        std::string err, summary;
        CHECK(!st.done(err, summary));   // shutdown after the first request: the second's records were never used
        CHECK(err == "STRATA_DBG_ROUTE_OVERRIDE: 4 of 8 records were never applied");
        CHECK(summary == "4 of 8 records applied");
        CHECK(request(st, {3}) == kLayers);
        CHECK(st.report() == "4 records applied by this prefill, 8 of 8 in all");
        err.clear();
        CHECK(st.done(err, summary));
        CHECK(err.empty());
        CHECK(summary == "8 of 8 records applied");
        fs::remove(p);
    }
    // a file made for one request: the second request runs on at position 5 without records, and the run passes
    {
        std::vector<Rec> recs;
        for (int32_t l = 0; l < kLayers; ++l) recs.push_back(rec(l, 0, 5));
        const fs::path p = temp_file("one", bytes(recs));
        rh::State st;
        st.open(p.string().c_str(), kLayers, kExperts, kK);
        CHECK(request(st, {5}) == kLayers);
        CHECK(st.report() == "4 records applied by this prefill, 4 of 4 in all");
        const rh::State::Chunk c = st.next(0, 3);
        CHECK(c.pos == 5 && c.record == nullptr && c.err.empty());
        CHECK(st.report() == "0 records applied by this prefill, 4 of 4 in all");
        std::string err, summary;
        CHECK(st.done(err, summary));
        fs::remove(p);
    }
    // a prompt in two chunks: records at both chunk starts are used, the counter is per layer
    {
        const fs::path p = temp_file("chunks", bytes({rec(2, 0, 4), rec(2, 4, 2)}));
        rh::State st;
        st.open(p.string().c_str(), kLayers, kExperts, kK);
        CHECK(request(st, {4, 2}) == 2);
        std::string err, summary;
        CHECK(st.done(err, summary));
        fs::remove(p);
    }
    // no file (STRATA_DBG_FEAT alone): the counter still runs, nothing to report
    {
        rh::State st;
        st.open(nullptr, kLayers, kExperts, kK);
        CHECK(st.next(1, 7).pos == 0);
        CHECK(st.next(1, 2).pos == 7);
        CHECK(st.next(0, 2).pos == 0);
        CHECK(st.report().empty());
        CHECK(!st.next(kLayers, 1).err.empty());
    }
    // the file was never read: the engine ended before any prompt reached the prefill
    {
        rh::State st;
        std::string err, summary;
        CHECK(!st.done(err, summary));
        CHECK(err == "STRATA_DBG_ROUTE_OVERRIDE: the file was never read (no prompt went through the prefill)");
    }
}

void test_records_that_do_not_fit() {
    // a record that starts inside a chunk stops the request
    {
        const fs::path p = temp_file("inside", bytes({rec(0, 3, 2)}));
        rh::State st;
        st.open(p.string().c_str(), kLayers, kExperts, kK);
        const rh::State::Chunk c = st.next(0, 5);
        CHECK(c.record == nullptr);
        CHECK(c.err == "the record at layer 0, position 3 starts inside the chunk at positions 0..4");
        fs::remove(p);
    }
    // a record at the chunk's start with another length
    {
        const fs::path p = temp_file("len", bytes({rec(1, 0, 4)}));
        rh::State st;
        st.open(p.string().c_str(), kLayers, kExperts, kK);
        const rh::State::Chunk c = st.next(1, 5);
        CHECK(c.record == nullptr);
        CHECK(c.err == "SIZE MISMATCH at layer 1, position 0: the record has 4 tokens, the chunk 5");
        fs::remove(p);
    }
    // a record past the end of the prompt is never used, and the run fails when the engine ends
    {
        const fs::path p = temp_file("past", bytes({rec(0, 0, 5), rec(0, 100, 5)}));
        rh::State st;
        st.open(p.string().c_str(), kLayers, kExperts, kK);
        CHECK(request(st, {5}) == 1);
        std::string err, summary;
        CHECK(!st.done(err, summary));
        CHECK(err == "STRATA_DBG_ROUTE_OVERRIDE: 1 of 2 records were never applied");
        fs::remove(p);
    }
}

void test_feat_writer() {
    const int32_t ids[4] = {1, 2, 3, 15};
    const float w[4] = {0.3f, 1.0f, -2.0f, std::numeric_limits<float>::quiet_NaN()};
    const uint16_t x[3] = {0x3f80, 0x4000, 0xbf80};
    // a record as the dump reads it: header, u16 ids, bf16 weights, bf16 router inputs with the flag
    {
        const fs::path p = fs::temp_directory_path() / "strata_route_hooks_test_feat";
        std::FILE* f = std::fopen(p.string().c_str(), "wb");
        CHECK(f != nullptr);
        CHECK(rh::write_feat(f, 3, 10, 2, ids, w, 4, x, 3));
        CHECK(rh::write_feat(f, 4, 10, 2, ids, w, 4, nullptr, 0));
        std::fclose(f);
        std::vector<char> b(16 + 8 + 8 + 6 + 16 + 8 + 8);
        f = std::fopen(p.string().c_str(), "rb");
        CHECK(f != nullptr && std::fread(b.data(), 1, b.size(), f) == b.size() && std::fgetc(f) == EOF);
        std::fclose(f);
        int32_t hd[4];
        std::memcpy(hd, b.data(), 16);
        CHECK(hd[0] == 3 && hd[1] == 10 && hd[2] == 2 && hd[3] == 1);
        uint16_t u[4];
        std::memcpy(u, b.data() + 16, 8);
        CHECK(u[0] == 1 && u[3] == 15);
        std::memcpy(u, b.data() + 24, 8);
        CHECK(u[0] == 0x3e9a && u[1] == 0x3f80 && u[2] == 0xc000 && (u[3] & 0x7f80) == 0x7f80 && (u[3] & 0x7f) != 0);
        std::memcpy(u, b.data() + 32, 6);
        CHECK(u[0] == 0x3f80 && u[2] == 0xbf80);
        std::memcpy(hd, b.data() + 38, 16);
        CHECK(hd[0] == 4 && hd[3] == 0);
        fs::remove(p);
    }
    // the file cannot be written: opened for reading only, and no file at all
    {
        const fs::path p = temp_file("feat_ro", {'x'});
        std::FILE* f = std::fopen(p.string().c_str(), "rb");
        CHECK(f != nullptr);
        CHECK(!rh::write_feat(f, 0, 0, 2, ids, w, 4, nullptr, 0));
        std::fclose(f);
        fs::remove(p);
        CHECK(!rh::write_feat(nullptr, 0, 0, 2, ids, w, 4, nullptr, 0));
    }
#if defined(__linux__)
    // a full disk: the write is buffered and fails at the flush
    if (std::FILE* f = std::fopen("/dev/full", "wb")) {
        CHECK(!rh::write_feat(f, 0, 0, 2, ids, w, 4, x, 3));
        std::fclose(f);
    }
#endif
}

// The stages of a layer split run their layers from their own threads at once: every record used once, every FEAT
// record whole.
void test_threads() {
    constexpr int kChunks = 200, kT = 2;
    std::vector<Rec> recs;
    for (int32_t l = 0; l < kLayers; ++l)
        for (int c = 0; c < kChunks; ++c) recs.push_back(rec(l, c * kT, kT));
    const fs::path p = temp_file("threads", bytes(recs));
    const fs::path fp = fs::temp_directory_path() / "strata_route_hooks_test_threads_feat";
    std::FILE* ff = std::fopen(fp.string().c_str(), "wb");
    CHECK(ff != nullptr);
    rh::State st;
    std::vector<int> bad(kLayers, 0);
    std::vector<std::thread> th;
    for (int32_t l = 0; l < kLayers; ++l)
        th.emplace_back([&, l] {
            st.open(p.string().c_str(), kLayers, kExperts, kK);
            for (int c = 0; c < kChunks; ++c) {
                const rh::State::Chunk ch = st.next(l, kT);
                if (!ch.err.empty() || ch.record == nullptr || ch.pos != c * kT) { ++bad[(size_t) l]; continue; }
                st.applied();
                if (!st.feat(ff, l, (int32_t) ch.pos, kT, ch.record->ids.data(), ch.record->w.data(), ch.record->ids.size(), nullptr, 0))
                    ++bad[(size_t) l];
            }
        });
    for (std::thread& t : th) t.join();
    std::fclose(ff);
    for (int b : bad) CHECK(b == 0);
    std::string err, summary;
    CHECK(st.done(err, summary));
    CHECK(summary == "800 of 800 records applied");
    // the dump: kLayers x kChunks records, each with its own layer's ids and the positions of that layer in order
    std::FILE* f = std::fopen(fp.string().c_str(), "rb");
    std::vector<int> next_pos(kLayers, 0);
    int n = 0, broken = 0;
    int32_t hd[4];
    while (f != nullptr && std::fread(hd, 4, 4, f) == 4) {
        std::vector<uint16_t> body((size_t) kT * kK * 2);
        if (hd[0] < 0 || hd[0] >= kLayers || hd[2] != kT || std::fread(body.data(), 2, body.size(), f) != body.size()) { ++broken; break; }
        const Rec want = rec(hd[0], hd[1], kT);
        for (size_t i = 0; i < want.ids.size(); ++i) broken += body[i] != (uint16_t) want.ids[i];
        broken += hd[1] != next_pos[(size_t) hd[0]];
        next_pos[(size_t) hd[0]] += kT;
        ++n;
    }
    if (f != nullptr) std::fclose(f);
    CHECK(n == kLayers * kChunks);
    CHECK(broken == 0);
    fs::remove(p);
    fs::remove(fp);
}

}  // namespace

int main() {
    test_mode_conflict();
    test_damaged_files();
    test_two_requests();
    test_records_that_do_not_fit();
    test_feat_writer();
    test_threads();
    if (g_fails != 0) {
        std::fprintf(stderr, "route_hooks_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("route_hooks_test: all checks passed\n");
    return 0;
}
