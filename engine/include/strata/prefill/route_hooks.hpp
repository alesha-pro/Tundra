// include/strata/prefill/route_hooks.hpp - the routing research hooks of Prefill::run_impl without the GPU (header-only,
// C++17): STRATA_DBG_ROUTE_OVERRIDE's file reader, the per-layer position counter it shares with STRATA_DBG_FEAT, the
// check when the engine ends, the STRATA_DBG_FEAT record writer, and the start-up rule for the modes the hooks refuse.
//
// Positions: a position counts the tokens its layer has routed since the process started, as the STRATA_DBG_FEAT dump
// numbers them, so an override file made from the dump of a sequence of requests to one --serve process fits the same
// sequence.  There is one counter per process, so the hooks refuse --batch/--slots (requests in parallel would share
// it) and, with --serve, a prompt cache (a cached prefix skips the prefill, so its positions would not be counted) and short
// reads (a part of a prompt no longer than --short-read is read through the verify windows, not the prefill, so its positions
// would not be counted either).
// One request may still run the prefill from several threads: the stages of a layer split run their layers at once,
// so State takes a lock in every call and writes a STRATA_DBG_FEAT record whole under it.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill::route_hooks {

/// The start-up rule: "" when the hooks may run in this mode, otherwise the reason (strata-generate exits 2 with it).
/// `batch` is the --batch/--slots value (its slots path runs from 1), `prompt_cache` the --prompt-cache value, `short_read` the
/// --short-read value.
inline std::string mode_conflict(bool feat_set, bool override_set, bool serve, int batch, int prompt_cache, int64_t short_read) {
    if (!feat_set && !override_set) return "";
    const std::string which = feat_set && override_set ? "STRATA_DBG_FEAT and STRATA_DBG_ROUTE_OVERRIDE"
                              : feat_set              ? "STRATA_DBG_FEAT"
                                                      : "STRATA_DBG_ROUTE_OVERRIDE";
    if (batch > 0)
        return which + ": the routing research hooks count positions once per process and do not run with --batch/--slots";
    if (serve && prompt_cache > 0)
        return which + ": the routing research hooks need --prompt-cache 0 with --serve (a cached prefix skips the prefill, "
                       "and its positions would not be counted)";
    if (serve && short_read > 0)
        return which + ": the routing research hooks need --short-read 0 with --serve (a short part of a prompt is read through "
                       "the verify windows, not the prefill, and its positions would not be counted)";
    return "";
}

/// One override record: T x K expert ids and T x K weights for the chunk that starts at its layer and position.
struct Record {
    std::vector<int32_t> ids;
    std::vector<float> w;
};
using Records = std::map<std::pair<int32_t, int32_t>, Record>;   // (layer, position) -> record

/// Reads a whole override file: records of int32 layer, position, T, then T x K int32 ids, then T x K f32 weights.  The file
/// may name only some layers and positions, but a file that cannot be read whole, or a record that cannot be meant for this
/// model, is an error: a run must not pass for an overridden one when it is not.  Returns "" with the records in `out`, or
/// the reason with `out` empty.
inline std::string read_override(std::FILE* f, int32_t n_layers, int32_t n_expert, int32_t K, Records& out) {
    out.clear();
    if (f == nullptr) return "the file cannot be read";
    std::string bad;
    int32_t h[3];
    size_t got = 0;
    while (bad.empty() && (got = std::fread(h, 1, sizeof h, f)) == sizeof h) {
        if (h[0] < 0 || h[0] >= n_layers || h[1] < 0 || h[2] <= 0 || h[2] > (1 << 20)) {
            bad = "a record with an impossible layer, position or length (a STRATA_DBG_FEAT dump has another format)";
            break;
        }
        Record r;
        r.ids.resize((size_t) h[2] * (size_t) K);
        r.w.resize((size_t) h[2] * (size_t) K);
        if (std::fread(r.ids.data(), 4, r.ids.size(), f) != r.ids.size() || std::fread(r.w.data(), 4, r.w.size(), f) != r.w.size()) {
            bad = "the last record is cut short (a STRATA_DBG_FEAT dump has another format)";
            break;
        }
        for (int32_t id : r.ids)
            if (bad.empty() && (id < 0 || id >= n_expert)) bad = "an expert this model does not have (a STRATA_DBG_FEAT dump has another format)";
        for (float x : r.w)
            if (bad.empty() && !std::isfinite(x)) bad = "a weight that is not finite";
        if (bad.empty() && !out.emplace(std::make_pair(h[0], h[1]), std::move(r)).second) bad = "two records for one layer and position";
    }
    if (bad.empty() && std::ferror(f) != 0) bad = "the file could not be read to the end";
    if (bad.empty() && got != 0) bad = "the last record is cut short";
    if (bad.empty() && out.empty()) bad = "no records";
    if (!bad.empty()) out.clear();
    return bad;
}

/// A weight as the STRATA_DBG_FEAT dump stores it: bf16, rounded to nearest, a NaN kept a NaN.
inline uint16_t feat_bf16(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof b);
    return (b & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((b >> 16) | 64u) : (uint16_t) ((b + 0x8000u) >> 16);
}

/// One STRATA_DBG_FEAT record: int32 layer, position, T, flag; n = T x K u16 ids; n bf16 weights; and with `x` (flag 1)
/// nx bf16 router inputs.  False when any of it cannot be written; the file is flushed, so a full disk shows here.
inline bool write_feat(std::FILE* ff, int32_t l, int32_t pos, int32_t T, const int32_t* ids, const float* w, size_t n,
                       const uint16_t* x, size_t nx) {
    if (ff == nullptr) return false;
    std::vector<uint16_t> ids16(n), w16(n);
    for (size_t i = 0; i < n; ++i) {
        ids16[i] = (uint16_t) ids[i];
        w16[i] = feat_bf16(w[i]);
    }
    const int32_t hd[4] = {l, pos, T, x != nullptr ? 1 : 0};
    bool ok = std::fwrite(hd, 4, 4, ff) == 4 && std::fwrite(ids16.data(), 2, n, ff) == n && std::fwrite(w16.data(), 2, n, ff) == n;
    if (x != nullptr) ok = ok && std::fwrite(x, 2, nx, ff) == nx;
    return ok && std::fflush(ff) == 0 && std::ferror(ff) == 0;
}

/// The hooks' state for one process: the position counter of every layer and, with an override file, its records and
/// how many of them were used.  Every call takes the lock: the stages of a layer split call it from their own threads.
class State {
public:
    /// At the first chunk, when the model's sizes are known; later calls do nothing.  `override_path` null: no override
    /// file (the counter still runs, for STRATA_DBG_FEAT).  True for the call that opened it.
    bool open(const char* override_path, int32_t n_layers, int32_t n_expert, int32_t K) {
        std::lock_guard<std::mutex> lk(mu_);
        if (opened_) return false;
        K_ = K;
        posl_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
        if (override_path != nullptr) {
            std::FILE* f = std::fopen(override_path, "rb");
            bad_ = read_override(f, n_layers, n_expert, K, records_);
            if (f != nullptr) std::fclose(f);
            n_records_ = bad_.empty() ? (int64_t) records_.size() : -2;
        }
        opened_ = true;
        return true;
    }
    /// Why the override file was rejected ("" when it was not, or there is none).
    std::string rejected() const {
        std::lock_guard<std::mutex> lk(mu_);
        return bad_;
    }
    size_t records() const {
        std::lock_guard<std::mutex> lk(mu_);
        return records_.size();
    }

    /// One chunk of T tokens routed by layer `l`.
    struct Chunk {
        int64_t pos = 0;                  // the position the chunk starts at
        const Record* record = nullptr;   // the record to put in place of its routing, or none
        std::string err;                  // a record that starts inside the chunk, or one at its start with another length
    };
    /// Moves the layer's counter past the chunk and says what the override file has for it.
    Chunk next(int32_t l, int64_t T) {
        std::lock_guard<std::mutex> lk(mu_);
        Chunk c;
        if (l < 0 || (size_t) l >= posl_.size()) {
            c.err = "layer " + std::to_string(l) + " is not a layer of this model";
            return c;
        }
        c.pos = posl_[(size_t) l];
        posl_[(size_t) l] += T;
        if (records_.empty() || c.pos >= (int64_t) std::numeric_limits<int32_t>::max()) return c;
        const auto inside = records_.lower_bound({l, (int32_t) c.pos + 1});   // a record this chunk runs past is never used
        if (inside != records_.end() && inside->first.first == l && (int64_t) inside->first.second < c.pos + T) {
            c.err = "the record at layer " + std::to_string(l) + ", position " + std::to_string(inside->first.second) +
                    " starts inside the chunk at positions " + std::to_string(c.pos) + ".." + std::to_string(c.pos + T - 1);
            return c;
        }
        const auto it = records_.find({l, (int32_t) c.pos});
        if (it == records_.end()) return c;
        if ((int64_t) it->second.ids.size() != T * K_) {
            c.err = "SIZE MISMATCH at layer " + std::to_string(l) + ", position " + std::to_string(c.pos) + ": the record has " +
                    std::to_string(it->second.ids.size() / (size_t) K_) + " tokens, the chunk " + std::to_string(T);
            return c;
        }
        c.record = &it->second;
        return c;
    }
    /// A record was put in place (after its copy succeeded).
    void applied() {
        std::lock_guard<std::mutex> lk(mu_);
        ++applied_;
    }
    /// write_feat under the lock, so the records of stages running at once are not interleaved.
    bool feat(std::FILE* ff, int32_t l, int32_t pos, int32_t T, const int32_t* ids, const float* w, size_t n, const uint16_t* x, size_t nx) {
        std::lock_guard<std::mutex> lk(mu_);
        return write_feat(ff, l, pos, T, ids, w, n, x, nx);
    }

    /// After a prefill call: "N records applied by this prefill, M of K in all"; "" when no file was read.
    std::string report() {
        std::lock_guard<std::mutex> lk(mu_);
        if (n_records_ < 0) return "";
        const int64_t now = applied_ - reported_;
        reported_ = applied_;
        return std::to_string(now) + " records applied by this prefill, " + std::to_string(applied_) + " of " +
               std::to_string(n_records_) + " in all";
    }
    /// When the engine ends with STRATA_DBG_ROUTE_OVERRIDE set: true when every record of the file was used; otherwise
    /// false with the reason in `err`.  `summary` gets "M of K records applied" when the file was read.
    bool done(std::string& err, std::string& summary) const {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t k = n_records_, a = applied_;
        if (k == -1) { err = "STRATA_DBG_ROUTE_OVERRIDE: the file was never read (no prompt went through the prefill)"; return false; }
        if (k < 0) { err = "STRATA_DBG_ROUTE_OVERRIDE: the file was rejected"; return false; }
        summary = std::to_string(a) + " of " + std::to_string(k) + " records applied";
        if (a < k) {
            err = "STRATA_DBG_ROUTE_OVERRIDE: " + std::to_string(k - a) + " of " + std::to_string(k) + " records were never applied";
            return false;
        }
        return true;
    }

private:
    mutable std::mutex mu_;
    bool opened_ = false;
    int32_t K_ = 0;
    std::vector<int64_t> posl_;   // per layer, the tokens it has routed since the process started
    Records records_;
    std::string bad_;
    int64_t n_records_ = -1;   // -1 before the file is read, -2 when it is rejected
    int64_t applied_ = 0;
    int64_t reported_ = 0;
};

}  // namespace strata::prefill::route_hooks
