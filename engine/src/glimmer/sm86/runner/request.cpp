#include "request.hpp"
#include "tundra/core/additive_cvec.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace glimmer {
namespace {
bool extract_req_id_value(const nlohmann::json& v, std::string& out) noexcept {
    try {
        if (v.is_string()) {
            out = v.get<std::string>();
        } else if (v.is_number_unsigned()) {
            out = std::to_string(v.get<uint64_t>());
        } else if (v.is_number_integer()) {
            out = std::to_string(v.get<int64_t>());
        } else {
            out.clear();
            return false;
        }
        if (out.empty() || out.size() > 128) {
            out.clear();
            return false;
        }
        return true;
    } catch (...) {
        out.clear();
        return false;
    }
}
} // namespace

bool extract_req_id_json(const std::string& line, std::string& out_req_id) noexcept {
    out_req_id.clear();
    try {
        auto j = nlohmann::json::parse(line, nullptr, false);
        if (!j.is_object() || !j.contains("req_id")) return false;
        return extract_req_id_value(j["req_id"], out_req_id);
    } catch (...) {
        out_req_id.clear();
        return false;
    }
}

bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens,Options* options) {
    using json=nlohmann::json;
    if(line.size()>size_t(capacity)*16+256) return false;
    auto j=json::parse(line,nullptr,false);
    if(!j.is_object() || (!options && j.size()!=2) || !j.contains("ids") || !j.contains("max_tokens"))
        return false;
    if(options){
        *options=Options{};
        auto& o=*options;
        for(auto& [key,v]:j.items()){
            if(key=="ids" || key=="max_tokens")continue;
            if(key=="stream" && v.is_boolean())o.stream=v;
            else if(key=="feedback" && v.is_boolean())o.feedback=v;
            else if(key=="reuse" && v.is_boolean())o.reuse=v;
            else if(key=="image_rows" && v.is_number_unsigned() && v.get<uint64_t>()<=8192)o.image_rows=v;
            else if(key=="temperature" && v.is_number() && v>=0 && v<=2)o.temperature=v;
            else if(key=="top_p" && v.is_number() && v>0 && v<=1)o.top_p=v;
            else if(key=="min_p" && v.is_number() && v>=0 && v<=1)o.min_p=v;
            else if(key=="top_k" && v.is_number_unsigned() && v.get<uint64_t>()<=uint64_t(vocab))o.top_k=v;
            else if(key=="seed" && v.is_number_integer()){o.seed=v.get<uint64_t>();o.rng.seed(o.seed);}
            else if(key=="cvec" && v.is_boolean()){o.has_cvec_enabled=true;o.cvec_enabled=v;}
            else if(key=="cvec_scale" && v.is_number() && std::isfinite(v.get<double>()) &&
                    std::fabs(v.get<double>())<=3.4028234663852886e38){
                o.has_cvec_scale=true;o.cvec_scale=static_cast<float>(v.get<double>());
            }
            else if(key=="cvec_start" && v.is_number_unsigned() && v.get<uint64_t>()<=2147483647ULL){
                o.has_cvec_start=true;o.cvec_start=v.get<int>();
            }
            else if(key=="cvec_gate" && v.is_string()){
                const std::string gs=v.get<std::string>();
                tundra::core::CvecGateMode gm=tundra::core::CvecGateMode::Think;
                if(!tundra::core::parse_cvec_gate(gs, gm))return false;
                o.has_cvec_gate=true;o.cvec_gate=tundra::core::cvec_gate_name(gm);
            }
            else if(key=="cvec_deadline" && v.is_number_unsigned() && v.get<uint64_t>()<=2147483647ULL){
                o.has_cvec_deadline=true;o.cvec_deadline=v.get<int>();
            }
            else if(key=="req_id" && extract_req_id_value(v, o.req_id)){
                o.has_req_id=true;
            }
            else return false;
        }
        if(o.feedback && !o.stream)return false;
        if(o.temperature>0 && !j.contains("seed")){o.seed=std::random_device{}();o.rng.seed(o.seed);}
    }
    auto& input=j.at("ids");
    auto& limit=j.at("max_tokens");
    if(!input.is_array() || input.empty() || !limit.is_number_unsigned() ||
       limit.get<uint64_t>()<1 || limit.get<uint64_t>()>16384) return false;
    tokens=limit.get<int>();
    if(input.size()+tokens+16>size_t(capacity)) return false;
    ids.clear();
    for(auto& id:input){
        if(!id.is_number_unsigned() || id.get<uint64_t>()>=uint64_t(vocab)) return false;
        ids.push_back(id.get<int>());
    }
    if(options && options->image_rows){
        // Negative IDs never arrive from the wire. They index normalized BF16
        // rows for prefill only, and cannot match a text-only cache entry.
        int rows=0;
        for(auto& id:ids)if(id==200092)id=-(++rows);
        if(rows!=options->image_rows)return false;
    }
    return true;
}

// Input scores have already been rounded and soft-capped by the target.
int Options::sample(const std::vector<float>& logits){
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(),ids.end(),0);
    auto better=[&](int a,int b){
        return logits[a]==logits[b]?a<b:logits[a]>logits[b];
    };
    if(top_k && size_t(top_k)<ids.size()){
        std::nth_element(ids.begin(),ids.begin()+top_k,ids.end(),better);
        ids.resize(top_k);
    }
    double peak=logits[*std::min_element(ids.begin(),ids.end(),better)];
    if(min_p>0){
        double cutoff=peak+temperature*std::log(min_p);
        ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int i){return logits[i]<cutoff;}),ids.end());
    }
    if(top_p<1)std::sort(ids.begin(),ids.end(),better);
    std::vector<double> cdf;
    cdf.reserve(ids.size());
    double total=0;
    for(int i:ids){
        total+=std::exp((logits[i]-peak)/temperature);
        cdf.push_back(total);
    }
    auto end=std::lower_bound(cdf.begin(),cdf.end(),total*top_p);
    double draw=std::uniform_real_distribution<double>(0,*end)(rng);
    return ids[std::upper_bound(cdf.begin(),end,draw)-cdf.begin()];
}
}
