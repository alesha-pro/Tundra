// SPDX-License-Identifier: MIT
// src/artifact/fitq_v1_deprecated.cpp - DEPRECATED FITQ 1.0 binary container (.fitq) parser.
//
// Compiled only when TUNDRA_FITQ_V1 is enabled. Delete this file and fitq_v1_deprecated.hpp
// once FITQ 1.0 checkpoints are retired in favor of FITQ 2.0 sharded safetensors.
#define TUNDRA_FITQ_V1_INTERNAL 1
#include "strata/artifact/fitq_v1_deprecated.hpp"
#include "strata/quant/fitq_v1_deprecated.hpp"
#include "fitq_json_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>

namespace strata::artifact::fitq::v1_deprecated {

using internal::JParser;
using internal::JVal;
using strata::quant::fitq::FitqCode;
using strata::quant::fitq::FitqCodeSpec;
using strata::quant::fitq::TileOrder;

namespace {

bool is_pow2_u64(uint64_t x) noexcept {
    return x >= 1 && (x & (x - 1)) == 0;
}

}  // namespace

bool open_v1_container(
    FitqArchive& archive,
    const std::string& fitq_file_path,
    const FitqOpenOptions& opts,
    std::string& err) {
    namespace fs = std::filesystem;

    std::FILE* fp = std::fopen(fitq_file_path.c_str(), "rb");
    if (!fp) {
        err = "cannot open FITQ v1 file: " + fitq_file_path;
        return false;
    }

    uint8_t pre[16]{};
    if (std::fread(pre, 1, 16, fp) != 16 || std::memcmp(pre, "FITQ", 4) != 0) {
        std::fclose(fp);
        err = "invalid FITQ v1 magic in " + fitq_file_path;
        return false;
    }

    uint32_t ver = 0;
    uint64_t hlen = 0;
    std::memcpy(&ver, pre + 4, 4);
    std::memcpy(&hlen, pre + 8, 8);
    if (ver != 1u || hlen == 0 || ((16ull + hlen) % 64ull) != 0) {
        std::fclose(fp);
        err = "invalid FITQ v1 version or header alignment in " + fitq_file_path;
        return false;
    }

    std::string hdr(static_cast<size_t>(hlen), '\0');
    const size_t got = std::fread(hdr.data(), 1, static_cast<size_t>(hlen), fp);
    std::fclose(fp);
    if (got != static_cast<size_t>(hlen)) {
        err = "truncated FITQ v1 header in " + fitq_file_path;
        return false;
    }
    while (!hdr.empty() && hdr.back() == ' ') hdr.pop_back();

    JVal root;
    JParser parser(hdr);
    if (!parser.parse(root, err)) {
        err = "FITQ v1 header JSON parse error: " + err;
        return false;
    }

    const JVal* j_fmt = root.get("format");
    const JVal* j_ver = root.get("version");
    const JVal* j_meta = root.get("meta");
    const JVal* j_tensors = root.get("tensors");
    if (!j_fmt || !j_fmt->is_str() || j_fmt->s != "FITQ" ||
        !j_ver || !j_ver->is_int() || j_ver->i != 1 ||
        !j_meta || !j_meta->is_obj() || !j_tensors || !j_tensors->is_obj()) {
        err = "FITQ v1 header missing format/version/meta/tensors";
        return false;
    }

    if (const JVal* j_partial = j_meta->get("partial"); j_partial && !j_partial->is_null() && !opts.allow_partial) {
        err = "FITQ v1 checkpoint is partial (pass allow_partial to open)";
        return false;
    }
    if (const JVal* j_trim = j_meta->get("trim"); j_trim && !j_trim->is_null() && !opts.allow_trim && !opts.allow_partial) {
        err = "FITQ v1 checkpoint is trimmed/incomplete";
        return false;
    }

    if (opts.warn_on_deprecated_v1) {
        std::fprintf(stderr,
                     "tundra: [deprecated] opening FITQ 1.0 container '%s'; FITQ 1.0 is deprecated and "
                     "will be removed once FITQ 2.0 sharded safetensors checkpoints are standard\n",
                     fitq_file_path.c_str());
    }

    auto st = archive.mutable_state_internal();
    st.version = 1u;
    st.tile_order = TileOrder::OutputMajor;
    st.manifest_path = fitq_file_path;
    st.root_dir = fs::path(fitq_file_path).parent_path().string();
    st.a8_block_size = 0;  // FITQ 1.0 uses whole-token A8

    if (const JVal* snap = j_meta->get("snapshot"); snap && snap->is_str()) st.snapshot = snap->s;
    if (const JVal* wsha = j_meta->get("weights_sha256"); wsha && wsha->is_str()) st.weights_sha256 = wsha->s;
    if (const JVal* sig = j_meta->get("signature"); sig && sig->is_str()) st.signature = sig->s;
    if (const JVal* a8 = j_meta->get("a8_block_size"); a8 && a8->is_int() && a8->i >= 16 && is_pow2_u64(static_cast<uint64_t>(a8->i))) {
        st.a8_block_size = static_cast<size_t>(a8->i);
    }

    if (const JVal* j_names = j_meta->get("names"); j_names && j_names->is_obj()) {
        if (const JVal* v = j_names->get("embedding"); v && v->is_str()) st.names.embedding = v->s;
        if (const JVal* v = j_names->get("experts"); v && v->is_str()) st.names.experts = v->s;
        if (const JVal* v = j_names->get("head"); v && v->is_str()) st.names.head = v->s;
        if (const JVal* v = j_names->get("layers"); v && v->is_str()) st.names.layers = v->s;
    }
    if (const JVal* j_model = j_meta->get("model"); j_model && j_model->is_obj()) {
        if (const JVal* mt = j_model->get("model_type"); mt && mt->is_str()) st.model.model_type = mt->s;
        if (const JVal* cs = j_model->get("config_sha256"); cs && cs->is_str()) st.model.config_sha256 = cs->s;
        if (const JVal* cfg = j_model->get("config"); cfg && cfg->is_obj()) {
            st.model.config_json.assign(hdr.data() + cfg->raw_begin, cfg->raw_end - cfg->raw_begin);
            if (st.model.model_type.empty()) {
                if (const JVal* mt = cfg->get("model_type"); mt && mt->is_str()) st.model.model_type = mt->s;
            }
        }
    }
    if (const JVal* j_draft = j_meta->get("drafter"); j_draft && j_draft->is_obj()) {
        st.drafter.present = true;
        if (const JVal* tgt = j_draft->get("target"); tgt && tgt->is_obj()) {
            if (const JVal* v = tgt->get("model_type"); v && v->is_str()) st.drafter.target_model_type = v->s;
            if (const JVal* v = tgt->get("config_sha256"); v && v->is_str()) st.drafter.target_config_sha256 = v->s;
            if (const JVal* v = tgt->get("weights_sha256"); v && v->is_str()) st.drafter.target_weights_sha256 = v->s;
        }
        st.drafter.has_hot_vocab = (j_draft->get("hot_vocab") != nullptr && !j_draft->get("hot_vocab")->is_null());
    }

    const uint64_t payload_base = (16ull + hlen + 63ull) & ~63ull;
    std::error_code ec;
    const uint64_t main_size = fs::file_size(fitq_file_path, ec);
    if (ec || main_size < payload_base) {
        err = "cannot stat or truncated FITQ v1 file: " + fitq_file_path;
        return false;
    }

    FitqShardInfo main_shard;
    main_shard.file = fs::path(fitq_file_path).filename().string();
    main_shard.full_path = fitq_file_path;
    main_shard.bytes = main_size;
    main_shard.data_offset = payload_base;
    st.shards.push_back(std::move(main_shard));

    const JVal* j_tsha = j_meta->get("tensor_sha256");
    st.tensor_order.reserve(j_tensors->obj.size());

    for (const auto& [tname, rec] : j_tensors->obj) {
        if (!rec.is_obj()) { err = "FITQ v1 tensor '" + tname + "' not an object"; return false; }
        const JVal* j_kind = rec.get("kind");
        const JVal* j_parts = rec.get("parts");
        const JVal* j_shape = rec.get("shape");
        if (!j_kind || !j_kind->is_str() || !j_parts || !j_parts->is_obj() || !j_shape || !j_shape->is_arr()) {
            continue;  // FITQ 1.0 rule 11.1: skip unknown/unrecognized records unless needed
        }

        FitqTensor t;
        t.name = tname;
        t.shard_idx = 0;
        t.tile_order = TileOrder::OutputMajor;
        t.s_row_is_fp32 = false;
        if (const JVal* jl = rec.get("layer"); jl && jl->is_int()) t.layer = static_cast<int32_t>(jl->i);
        if (const JVal* jr = rec.get("role"); jr && jr->is_str()) t.role = jr->s;
        for (const auto& d : j_shape->arr) {
            if (!d.is_int() || d.i < 0) { err = "FITQ v1 invalid shape on " + tname; return false; }
            t.shape.push_back(d.i);
        }
        if (j_tsha && j_tsha->is_obj()) {
            if (const JVal* h = j_tsha->get(tname); h && h->is_str()) t.tensor_sha256 = h->s;
        }
        if (const JVal* sdt = rec.get("s_row_dtype"); sdt && sdt->is_str() && sdt->s == "fp32") {
            t.s_row_is_fp32 = true;
        }

        auto parse_part = [&](const std::string& pname, FitqPartLoc& out_loc) -> bool {
            const JVal* arr = j_parts->get(pname);
            if (!arr || !arr->is_arr() || arr->arr.size() != 2 ||
                !arr->arr[0].is_int() || !arr->arr[1].is_int() || arr->arr[0].i < 0 || arr->arr[1].i < 0) {
                return false;
            }
            const uint64_t rel_off = static_cast<uint64_t>(arr->arr[0].i);
            const uint64_t nbytes  = static_cast<uint64_t>(arr->arr[1].i);
            if (payload_base + rel_off + nbytes > main_size) return false;
            out_loc.shard_idx = 0;
            out_loc.file_offset = payload_base + rel_off;
            out_loc.size = nbytes;
            out_loc.st_name = pname;
            t.parts_sorted.emplace_back(pname, out_loc);
            return true;
        };

        const std::string& ks = j_kind->s;
        if (ks == "packed") {
            t.kind = FitqKind::Packed;
            const JVal* j_code = rec.get("code");
            const JVal* j_unit = rec.get("unit");
            const JVal* j_ri = rec.get("rot_in");
            const JVal* j_ro = rec.get("rot_out");
            const JVal* j_si = rec.get("sign_in");
            if (!j_code || !j_code->is_str() || !j_unit || !j_unit->is_number()) continue;
            t.code = strata::quant::fitq::v1_deprecated::parse_code_v1(j_code->s);
            if (t.code == FitqCode::Unknown) continue;
            const FitqCodeSpec* spec = strata::quant::fitq::code_spec(t.code);
            if (!spec) continue;
            if (const JVal* je = rec.get("effort"); je && je->is_str()) t.effort = je->s;
            t.unit = static_cast<float>(j_unit->as_double());
            t.rot_in = (j_ri && j_ri->is_int() && j_ri->i >= 1) ? static_cast<uint32_t>(j_ri->i) : 1u;
            t.rot_out = (j_ro && j_ro->is_int() && j_ro->i >= 1) ? static_cast<uint32_t>(j_ro->i) : 1u;
            if (j_si && j_si->is_str()) t.sign_in = j_si->s;
            if (!parse_part("streams", t.streams) || !parse_part("s_row", t.s_row)) {
                err = "FITQ v1 packed tensor '" + tname + "' missing valid streams/s_row parts";
                return false;
            }
            if (t.rot_out > 1 && !parse_part("out_signs", t.out_signs)) {
                err = "FITQ v1 packed tensor '" + tname + "' missing out_signs";
                return false;
            }
        } else if (ks == "plain8") {
            t.kind = FitqKind::Plain8;
            t.code = FitqCode::Plain8;
            const JVal* j_ri = rec.get("rot_in");
            const JVal* j_ro = rec.get("rot_out");
            const JVal* j_si = rec.get("sign_in");
            t.rot_in = (j_ri && j_ri->is_int() && j_ri->i >= 1) ? static_cast<uint32_t>(j_ri->i) : 1u;
            t.rot_out = (j_ro && j_ro->is_int() && j_ro->i >= 1) ? static_cast<uint32_t>(j_ro->i) : 1u;
            if (j_si && j_si->is_str()) t.sign_in = j_si->s;
            if (!parse_part("u8", t.u8) || !parse_part("s_row", t.s_row)) {
                err = "FITQ v1 plain8 tensor '" + tname + "' missing valid u8/s_row parts";
                return false;
            }
            if (t.rot_out > 1 && !parse_part("out_signs", t.out_signs)) {
                err = "FITQ v1 plain8 tensor '" + tname + "' missing out_signs";
                return false;
            }
        } else if (ks == "int8row") {
            t.kind = FitqKind::Int8Row;
            t.s_row_is_fp32 = false;
            if (!parse_part("u8", t.u8) || !parse_part("scale", t.scale)) {
                err = "FITQ v1 int8row tensor '" + tname + "' missing valid u8/scale parts";
                return false;
            }
        } else if (ks == "packedrow") {
            t.kind = FitqKind::PackedRow;
            t.s_row_is_fp32 = false;
            const JVal* j_code = rec.get("code");
            const JVal* j_unit = rec.get("unit");
            if (!j_code || !j_code->is_str() || !j_unit || !j_unit->is_number()) continue;
            t.code = strata::quant::fitq::v1_deprecated::parse_code_v1(j_code->s);
            if (t.code == FitqCode::Unknown) continue;
            t.unit = static_cast<float>(j_unit->as_double());
            if (!parse_part("streams", t.streams) || !parse_part("scale", t.scale)) {
                err = "FITQ v1 packedrow tensor '" + tname + "' missing valid streams/scale parts";
                return false;
            }
        } else if (ks == "exact") {
            t.kind = FitqKind::Exact;
            if (const JVal* dt = rec.get("dtype"); dt && dt->is_str()) t.dtype = dt->s;
            if (!parse_part("data", t.data)) {
                err = "FITQ v1 exact tensor '" + tname + "' missing valid data part";
                return false;
            }
        } else if (ks == "signs") {
            t.kind = FitqKind::Signs;
            if (const JVal* jb = rec.get("block"); jb && jb->is_int()) t.block = static_cast<uint32_t>(jb->i);
            if (const JVal* jn = rec.get("n"); jn && jn->is_int()) t.n_signs = static_cast<uint64_t>(jn->i);
            if (!parse_part("bits", t.bits)) {
                err = "FITQ v1 signs tensor '" + tname + "' missing valid bits part";
                return false;
            }
        } else {
            continue;  // unknown kind skipped per FITQ 1.0 section 11.1
        }

        std::sort(t.parts_sorted.begin(), t.parts_sorted.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        st.tensor_order.push_back(tname);
        st.tensors.emplace(tname, std::move(t));
    }

    if (!archive.map_open_shards(opts.mmap_shards, err)) return false;
    if (opts.verify_all_tensors && !archive.verify_all_tensor_sha256(err)) return false;
    return true;
}

}  // namespace strata::artifact::fitq::v1_deprecated
