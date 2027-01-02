#include "runner/request.hpp"
#include "runner/control.hpp"
#include "runner/runner_policy.hpp"
#include "glimmer/weights/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/frost.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    std::vector<int> ids;
    int tokens=0;
    auto parse=[&](const char* s){return glimmer::parse_request(s,32,202048,ids,tokens);};
    if(!parse(R"({"ids":[0,202047],"max_tokens":14})") ||
       tokens!=14 || ids!=std::vector<int>{0,202047})
        throw std::runtime_error("valid request");
    for(auto s:{"", "[]", "null", R"({"ids":[0]})",
                R"({"ids":[0,1],"max_tokens":15})", R"({"ids":[],"max_tokens":1})",
                R"({"ids":[202048],"max_tokens":1})", R"({"ids":[-1],"max_tokens":1})",
                R"({"ids":[0],"max_tokens":0})", R"({"ids":[0],"max_tokens":1.25})",
                R"({"ids":[0],"max_tokens":18446744073709551615})"})
        if(parse(s)) throw std::runtime_error("invalid request accepted");
    if(!parse(R"({"ids":[0],"max_tokens":1})") || tokens!=1 || ids.size()!=1)
        throw std::runtime_error("state after invalid input");

    glimmer::Options options;
    if(!glimmer::parse_request(R"({"ids":[3,200092,200092],"image_rows":2,"max_tokens":1})",
                               32,202048,ids,tokens,&options) || ids!=std::vector<int>{3,-1,-2})
        throw std::runtime_error("image row indexing");
    for(auto rows:{"2","0.5","-1","8193"})
        if(glimmer::parse_request(std::string(R"({"ids":[200092],"max_tokens":1,"image_rows":)")+rows+"}",
                                  32,202048,ids,tokens,&options))
            throw std::runtime_error("invalid image rows accepted");
    auto opts=[&](std::string fields){
        return glimmer::parse_request(R"({"ids":[1],"max_tokens":1,)"+fields+"}",32,4,ids,tokens,&options);
    };
    for(auto s:{R"("stream":1)", R"("feedback":true)", R"("temperature":-1)",
                R"("top_k":5)", R"("top_k":-1)", R"("seed":2.5)", R"("min_p":1.1)",
                R"("reuse":0)", R"("top_p":0)", R"("unknown":false)",
                R"("req_id":"")", R"("req_id":[])", R"("req_id":true)"}){
        if(opts(s))throw std::runtime_error("invalid option accepted");
    }
    if(!opts(R"("req_id":"slot-7")") || !options.has_req_id || options.req_id!="slot-7")
        throw std::runtime_error("string req_id");
    if(!opts(R"("req_id":42)") || !options.has_req_id || options.req_id!="42")
        throw std::runtime_error("integer req_id");
    {
        std::string extracted;
        if(!glimmer::extract_req_id_json(R"({"ids":[1],"req_id":"abc-9"})",extracted) || extracted!="abc-9")
            throw std::runtime_error("extract string req_id");
        if(!glimmer::extract_req_id_json(R"({"ids":[1],"req_id":-17})",extracted) || extracted!="-17")
            throw std::runtime_error("extract signed req_id");
        if(!glimmer::extract_req_id_json(R"({"ids":[1],"req_id":18446744073709551615})",extracted)
           || extracted!="18446744073709551615")
            throw std::runtime_error("extract unsigned req_id");
        const std::string too_long = R"({"req_id":")" + std::string(129,'x') + R"("})";
        for(const std::string& bad:{
            std::string{},
            std::string{"not-json"},
            std::string{"[1,2,3]"},
            std::string{R"({"ids":[1]})"},
            std::string{R"({"ids":[1],"req_id":[]})"},
            std::string{R"({"ids":[1],"req_id":{}})"},
            std::string{R"({"ids":[1],"req_id":null})"},
            std::string{R"({"ids":[1],"req_id":true})"},
            std::string{R"({"ids":[1],"req_id":false})"},
            std::string{R"({"ids":[1],"req_id":1.5})"},
            std::string{R"({"ids":[1],"req_id":""})"},
            too_long
        }){
            extracted="sentinel";
            if(glimmer::extract_req_id_json(bad,extracted) || !extracted.empty())
                throw std::runtime_error("extract_req_id_json accepted invalid req_id");
        }
    }
    if(!opts(R"("stream":true,"feedback":true,"reuse":false,"temperature":1,"seed":-1,"top_k":1)")
       || !options.feedback || options.reuse || options.sample({1,2,5,4})!=2)
        throw std::runtime_error("stream or top-k");
    for(auto s:{R"("temperature":1,"min_p":0.9)",R"("temperature":1,"top_p":0.1)"}) {
        if(!opts(s)||options.top_k||options.stream||!options.reuse)
            throw std::runtime_error("options reset");
        for(int i=0;i<32;i++)
            if(options.sample({1,2,5,4})!=2)throw std::runtime_error("sample filter");
    }

    glimmer::Control v;
    v.load("","0.25","51:51");
    if(v.first!=51 || v.last!=51 || v.scale!=0.25f || !v.directions.empty())
        throw std::runtime_error("control settings");
    v.load("","0.25","0:1");
    if(v.first!=0 || v.last!=1)
        throw std::runtime_error("layer 0 control range");
    for(auto range:{"-1:1","51:52","2:1","1","1:1:1","1:"}){
        try { v.load("","1",range); }
        catch(const std::runtime_error&) { continue; }
        throw std::runtime_error("invalid layer range accepted");
    }

    // Tight paged KV pool page-requirement and reservation boundaries (512 tokens/page).
    if(glimmer::paged_kv_required_pages(1,1)!=1 ||
       glimmer::paged_kv_required_pages(512,1)!=1 ||
       glimmer::paged_kv_required_pages(512,2)!=2 ||
       glimmer::paged_kv_required_pages(4600,8)!=9 ||
       glimmer::paged_kv_required_pages(4601,8)!=9 ||
       glimmer::paged_kv_required_pages(4602,8)!=10 ||
       glimmer::paged_kv_required_pages(4605,8)!=10 ||
       glimmer::paged_kv_required_pages(4607,8)!=10 ||
       glimmer::paged_kv_required_pages(4608,8)!=10 ||
       glimmer::paged_kv_required_pages(4608,1)!=9 ||
       glimmer::paged_kv_required_pages(2600,8)!=6)
        throw std::runtime_error("paged_kv_required_pages boundary mismatch");

    using Adm = glimmer::PagedKvAdmission;
    if(glimmer::classify_paged_kv_admission(9,9,0,false,glimmer::paged_kv_required_pages(4607,8))!=Adm::Reject ||
       glimmer::classify_paged_kv_admission(9,9,0,true,glimmer::paged_kv_required_pages(4605,8))!=Adm::Reject ||
       glimmer::classify_paged_kv_admission(9,9,0,false,glimmer::paged_kv_required_pages(4608,8))!=Adm::Reject ||
       glimmer::classify_paged_kv_admission(9,9,0,false,glimmer::paged_kv_required_pages(4601,8))!=Adm::Admit ||
       glimmer::classify_paged_kv_admission(9,3,0,true,glimmer::paged_kv_required_pages(2600,8))!=Adm::Wait ||
       glimmer::classify_paged_kv_admission(9,4,1,true,glimmer::paged_kv_required_pages(2559,8))!=Adm::Wait ||
       glimmer::classify_paged_kv_admission(9,3,0,false,glimmer::paged_kv_required_pages(2600,8))!=Adm::Reject)
        throw std::runtime_error("classify_paged_kv_admission boundary mismatch");

    // Unified per-rank multi-slot VRAM ledger consistency across preflight, KV pool, and W4 cache.
    {
        constexpr std::size_t kMiB = 1ULL << 20;
        constexpr std::size_t kPageBytes = 13312ULL * 1024ULL;
        glimmer::MultiSlotRankVramLedger base{};
        base.arena_bytes = 8300ULL * kMiB + 321000ULL;
        base.fast_fixed_bytes = glimmer::kMultiSlotFastPrefillFixedBytes;

        const std::size_t min_req = base.min_required_bytes(4, kPageBytes);
        const std::size_t exact_min_mib = (min_req + kMiB - 1) / kMiB;
        const std::size_t exact_min_budget = exact_min_mib * kMiB;
        if (exact_min_budget < min_req ||
            base.effective_headroom(16000ULL * kMiB, exact_min_budget) / kPageBytes < 4) {
            throw std::runtime_error("preflight minimum budget does not afford min_pages post-upload");
        }

        glimmer::MultiSlotRankVramLedger tp_host = base;
        glimmer::MultiSlotRankVramLedger tp_peer = base;
        tp_peer.tp_peer_bytes = glimmer::kMultiSlotTpPeerBytes;
        if (tp_peer.min_required_bytes(4, kPageBytes) - tp_host.min_required_bytes(4, kPageBytes) !=
            glimmer::kMultiSlotTpPeerBytes) {
            throw std::runtime_error("TP peer transport bytes omitted from ledger");
        }

        const std::size_t budget_12g = 12288ULL * kMiB;
        const std::size_t lora_416m = 416ULL * kMiB + 262144ULL;
        glimmer::MultiSlotRankVramLedger with_lora = base;
        with_lora.lora_bytes = lora_416m;
        const std::size_t pages_base = base.effective_headroom(20000ULL * kMiB, budget_12g) / kPageBytes;
        const std::size_t pages_lora = with_lora.effective_headroom(20000ULL * kMiB, budget_12g) / kPageBytes;
        if (pages_lora >= pages_base ||
            with_lora.total_used() + pages_lora * kPageBytes > budget_12g) {
            throw std::runtime_error("LoRA bytes omitted from KV page pool headroom");
        }

        // Simulate post-KV W4 cache sizing at cap=4096 (32 pages) with 416 MiB LoRA.
        glimmer::MultiSlotRankVramLedger post_kv_base = base;
        post_kv_base.arena_bytes += 32ULL * kPageBytes;
        glimmer::MultiSlotRankVramLedger post_kv_lora = with_lora;
        post_kv_lora.arena_bytes += 32ULL * kPageBytes;
        const std::size_t w4_base = post_kv_base.effective_headroom(20000ULL * kMiB, budget_12g);
        const std::size_t w4_lora = post_kv_lora.effective_headroom(20000ULL * kMiB, budget_12g);
        if (w4_base - w4_lora != lora_416m ||
            post_kv_lora.total_used() + w4_lora > budget_12g) {
            throw std::runtime_error("LoRA bytes omitted from FastPrefill W4 cache budget");
        }
    }

    // P0-2: Pure-CPU PLAN device resolution (both orders {2,4} & {4,2}, primary != 0, explicit --gpu-ids).
    {
        std::vector<std::vector<int>> resolved;
        std::string err;
        // Order {2, 4} with primary=0, 4 visible GPUs, native --mgpu auto deferred.
        if (!glimmer::resolve_plan_case_devices({2, 4}, true, true, false, 2, {}, false, 0, 4, resolved, err) ||
            resolved.size() != 2 || resolved[0] != std::vector<int>{0, 1} ||
            resolved[1] != std::vector<int>{0, 1, 2, 3}) {
            throw std::runtime_error("P0-2: auto PLAN {2,4} primary=0 failed: " + err);
        }
        // Order {4, 2} with primary=0, 4 visible GPUs, native --mgpu auto deferred.
        if (!glimmer::resolve_plan_case_devices({4, 2}, true, true, false, 2, {}, false, 0, 4, resolved, err) ||
            resolved.size() != 2 || resolved[0] != std::vector<int>{0, 1, 2, 3} ||
            resolved[1] != std::vector<int>{0, 1}) {
            throw std::runtime_error("P0-2: auto PLAN {4,2} primary=0 failed: " + err);
        }
        // Order {2, 4} and {4, 2} with primary=2 (non-zero primary!).
        if (!glimmer::resolve_plan_case_devices({2, 4}, true, true, false, 2, {}, true, 2, 4, resolved, err) ||
            resolved[0] != std::vector<int>{2, 3} || resolved[1] != std::vector<int>{2, 3, 0, 1}) {
            throw std::runtime_error("P0-2: auto PLAN {2,4} primary=2 failed: " + err);
        }
        if (!glimmer::resolve_plan_case_devices({4, 2}, true, true, false, 2, {}, true, 2, 4, resolved, err) ||
            resolved[0] != std::vector<int>{2, 3, 0, 1} || resolved[1] != std::vector<int>{2, 3}) {
            throw std::runtime_error("P0-2: auto PLAN {4,2} primary=2 failed: " + err);
        }
        // Explicit 4-GPU pool with deferred auto PLAN takes slices from explicit order only.
        if (!glimmer::resolve_plan_case_devices({2, 4}, true, true, false, 2, {3, 1, 2, 0}, true, 3, 4, resolved, err) ||
            resolved[0] != std::vector<int>{3, 1} || resolved[1] != std::vector<int>{3, 1, 2, 0}) {
            throw std::runtime_error("P0-2: explicit pool auto PLAN failed: " + err);
        }
        // Non-deferred explicit --gpu-ids {0,1} must reject topology 4.
        if (glimmer::resolve_plan_case_devices({4}, true, false, false, 2, {0, 1}, true, 0, 4, resolved, err)) {
            throw std::runtime_error("P0-2: non-deferred {0,1} must reject topology 4");
        }
        // SPMD rejects invalid topology 1 or 3.
        if (glimmer::resolve_plan_case_devices({3}, true, true, false, 2, {}, false, 0, 4, resolved, err)) {
            throw std::runtime_error("P0-2: SPMD must reject topology 3");
        }
    }

    // P0-3: Packed INT4 TP2xPP2 explicitly rejected; GGUF TP2xPP2 and packed TP2 allowed.
    {
        std::string err;
        if (glimmer::validate_spmd_weight_compatibility(true, 4, false, err)) {
            throw std::runtime_error("P0-3: packed INT4 TP2xPP2 must be rejected");
        }
        if (!glimmer::validate_spmd_weight_compatibility(true, 4, true, err)) {
            throw std::runtime_error("P0-3: GGUF TP2xPP2 should be allowed: " + err);
        }
        if (!glimmer::validate_spmd_weight_compatibility(true, 2, false, err)) {
            throw std::runtime_error("P0-3: packed INT4 TP2 should be allowed: " + err);
        }
    }

    // P0-4: GLIMMER_SIM_TP concat sizing and wide rejection.
    {
        if (glimmer::rank_concat_row_elems(true, false, 19968, 4096, 256, 2, 2) != 9984u) {
            throw std::runtime_error("P0-4: sim=2 GGUF no-draft concat row elems must be 9984");
        }
        if (glimmer::rank_concat_row_elems(true, false, 19968, 4096, 256, 4, 2) != 4992u) {
            throw std::runtime_error("P0-4: sim=4 sim_attn=2 GGUF no-draft concat row elems must be 4992");
        }
        std::string err;
        if (glimmer::validate_sim_tp_mode(2, 2, 1, true, err)) {
            throw std::runtime_error("P0-4: GLIMMER_SIM_TP with --fast-prefill wide must be rejected");
        }
        if (!glimmer::validate_sim_tp_mode(2, 2, 1, false, err)) {
            throw std::runtime_error("P0-4: GLIMMER_SIM_TP without wide should be allowed: " + err);
        }
    }

    // P2-1 & P2-4: --mgpu-wire conflicts/applicability and strict 0/1 env parsing.
    {
        std::string out_wire, err;
        if (glimmer::resolve_effective_mgpu_wire(false, true, "bf16", nullptr, out_wire, err)) {
            throw std::runtime_error("P2-1: --mgpu-wire without --mgpu must fail");
        }
        if (glimmer::resolve_effective_mgpu_wire(true, true, "bf16", "1", out_wire, err)) {
            throw std::runtime_error("P2-1: --mgpu-wire bf16 with TUNDRA_MGPU_FP32=1 must fail");
        }
        if (!glimmer::resolve_effective_mgpu_wire(true, false, "fp32", "1", out_wire, err) || out_wire != "fp32") {
            throw std::runtime_error("P2-1: default wire with TUNDRA_MGPU_FP32=1 must be fp32");
        }
        if (!glimmer::resolve_effective_mgpu_wire(true, true, "bf16", "0", out_wire, err) || out_wire != "bf16") {
            throw std::runtime_error("P2-1: --mgpu-wire bf16 with TUNDRA_MGPU_FP32=0 must be bf16");
        }
        if (glimmer::resolve_plan_case_wire(true, "bf16", "1", out_wire, err)) {
            throw std::runtime_error("P2-1: PLAN bf16 with TUNDRA_MGPU_FP32=1 must fail");
        }
        // P2-1: Explicit --mgpu-wire in non-stdio PLAN mode must reject BOTH conflict directions.
        if (glimmer::resolve_plan_case_wire(true, "bf16", nullptr, out_wire, err, true, "fp32")) {
            throw std::runtime_error("P2-1: CLI --mgpu-wire fp32 vs PLAN bf16 must fail");
        }
        if (glimmer::resolve_plan_case_wire(true, "fp32", nullptr, out_wire, err, true, "bf16")) {
            throw std::runtime_error("P2-1: CLI --mgpu-wire bf16 vs PLAN fp32 must fail");
        }
        if (!glimmer::resolve_plan_case_wire(true, "fp32", nullptr, out_wire, err, true, "fp32") || out_wire != "fp32") {
            throw std::runtime_error("P2-1: matching CLI fp32 and PLAN fp32 should pass: " + err);
        }
        if (!glimmer::resolve_plan_case_wire(true, "bf16", "0", out_wire, err, true, "bf16") || out_wire != "bf16") {
            throw std::runtime_error("P2-1: matching CLI bf16 and PLAN bf16 should pass: " + err);
        }
        bool flag = true;
        if (!glimmer::parse_strict_bool_env_value("TUNDRA_GLIMMER_GPU_FILTERED_SAMPLING", nullptr, true, flag, err) || !flag) {
            throw std::runtime_error("P2-4: unset env default failed");
        }
        if (!glimmer::parse_strict_bool_env_value("TUNDRA_GLIMMER_GPU_FILTERED_SAMPLING", "0", true, flag, err) || flag) {
            throw std::runtime_error("P2-4: env=0 failed");
        }
        if (!glimmer::parse_strict_bool_env_value("TUNDRA_GLIMMER_GPU_FILTERED_SAMPLING", "1", false, flag, err) || !flag) {
            throw std::runtime_error("P2-4: env=1 failed");
        }
        for (const char* bad_v : {"", "false", "true", "2", "-1", "yes"}) {
            if (glimmer::parse_strict_bool_env_value("TUNDRA_GLIMMER_GPU_FILTERED_SAMPLING", bad_v, true, flag, err)) {
                throw std::runtime_error(std::string("P2-4: invalid env accepted: ") + bad_v);
            }
        }
    }

    // P1-1 (C++): Glimmer dense FROST requires explicit codebook3 & codebook4 in GGUF
    // while keeping shared strata::GgufFile::frost_books() compatible with MoE v1 defaults.
    {
        auto write_min_frost_gguf = [](const std::filesystem::path& p, bool write_books) {
            using strata::MetaType;
            std::ofstream out(p, std::ios::binary);
            auto put = [&](auto v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
            auto text = [&](const std::string& s) {
                put(uint64_t(s.size()));
                out.write(s.data(), static_cast<std::streamsize>(s.size()));
            };
            put(uint32_t(0x46554747u));
            put(uint32_t(3u));
            put(uint64_t(0u));
            put(uint64_t(write_books ? 6u : 4u));
            text("general.architecture"); put(MetaType::STRING); text("muse-glimmer");
            text("tundra.frost.version"); put(MetaType::U32); put(uint32_t(1u));
            text("tundra.frost.profile"); put(MetaType::STRING); text("frost3.5");
            text("tundra.frost.method");  put(MetaType::STRING); text("full_k_cd_gptaq");
            if (write_books) {
                text("tundra.frost.codebook3"); put(MetaType::ARRAY); put(MetaType::I8);
                put(uint64_t(tundra::frost::defaults_zero.three.size()));
                out.write(reinterpret_cast<const char*>(tundra::frost::defaults_zero.three.data()),
                          static_cast<std::streamsize>(tundra::frost::defaults_zero.three.size()));
                text("tundra.frost.codebook4"); put(MetaType::ARRAY); put(MetaType::I8);
                put(uint64_t(tundra::frost::defaults.four.size()));
                out.write(reinterpret_cast<const char*>(tundra::frost::defaults.four.data()),
                          static_cast<std::streamsize>(tundra::frost::defaults.four.size()));
            }
            // Pad to 32B alignment.
            while ((out.tellp() % 32) != 0) out.put(0);
        };
        const auto tmp = std::filesystem::temp_directory_path();
        const auto p_no = tmp / "glimmer_test_frost_no_books.gguf";
        const auto p_yes = tmp / "glimmer_test_frost_explicit_books.gguf";
        write_min_frost_gguf(p_no, false);
        write_min_frost_gguf(p_yes, true);
        {
            strata::GgufFile f_no(p_no.string());
            // MoE compatibility: generic GgufFile still provides fallback defaults.
            if (f_no.frost_books() == nullptr) {
                throw std::runtime_error("P1-1: GgufFile fallback books should stay available for MoE");
            }
            if (glimmer::has_explicit_dense_frost_codebooks(f_no)) {
                throw std::runtime_error("P1-1: missing codebooks falsely reported as explicit");
            }
            bool threw = false;
            try { glimmer::require_dense_frost_codebooks(f_no, "blk.0.ffn_gate"); }
            catch (const std::runtime_error&) { threw = true; }
            if (!threw) throw std::runtime_error("P1-1: Glimmer dense FROST must reject v1 without explicit codebooks");

            strata::GgufFile f_yes(p_yes.string());
            if (!glimmer::has_explicit_dense_frost_codebooks(f_yes)) {
                throw std::runtime_error("P1-1: explicit codebooks not detected");
            }
            glimmer::require_dense_frost_codebooks(f_yes, "blk.0.ffn_gate");
        }
        std::error_code ec;
        std::filesystem::remove(p_no, ec);
        std::filesystem::remove(p_yes, ec);
    }

    std::cout<<"request tests passed\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
