// SPDX-License-Identifier: MIT
#include "strata/core/kv_ext_snapshot.hpp"
#include "strata/core/kv_kvarn.hpp"
#include "strata/core/on_device.hpp"
#include <cstring>
#include <algorithm>

namespace strata::core {
namespace {
KvExtHeader header(const QsaExtState& s, int64_t n) {
    const auto& c=s.config;
    return {1, kv_type::kSnapshotFlagKvExt, uint32_t(c.codec), uint32_t(c.k_bits),
            uint32_t(c.v_bits), uint32_t(c.sinkhorn_iters), c.pt_tokens, n,
            c.is_kvarn_codec() ? kv_ext_kvarn_commit_boundary(n,c.pt_tokens)/128 : 0,
            s.ring_cap,n%s.ring_cap};
}

int64_t ring_start(const KvExtHeader& h) {
    return h.k_bits ? kv_ext_kvarn_attn_boundary(h.tokens-1,h.tail) :
                      kv_ext_std_attn_boundary(h.tokens-1,h.tail);
}

size_t bytes(const KvExtHeader& h) {
    return sizeof(h)+(h.tokens-ring_start(h))*2048+h.groups*4*(kvarn_slice_bytes(h.k_bits)+kvarn_slice_bytes(h.v_bits));
}

bool transfer(const QsaExtState& s, const KvExtHeader& h, uint8_t* data, bool save, std::string& err) {
    const OnDevice on(s.device);
    auto part=[&](void* ptr, size_t n) {
        if (!n) return true;
        auto rc=save ? cudaMemcpy(data,ptr,n,cudaMemcpyDeviceToHost) :
                       cudaMemcpy(ptr,data,n,cudaMemcpyHostToDevice);
        data+=n;
        if (rc!=cudaSuccess) err=cudaGetErrorString(rc);
        return rc==cudaSuccess;
    };
    // Do not persist rejected drafts or rows left over from a previous sequence.
    // Keep the last query reproducible even if it just sealed a group.
    const auto start=ring_start(h);
    const auto offset=start%h.ring_cap;
    const auto count=h.tokens-start;
    const auto first=std::min(count,h.ring_cap-offset);
    for (int v=0;v<2;++v) {
        auto* plane=s.ring+v*h.ring_cap*512;
        if (!part(plane+offset*512,first*1024) || !part(plane,(count-first)*1024)) return false;
    }
    return part(s.keys,h.groups*4*kvarn_slice_bytes(h.k_bits)) &&
           part(s.values,h.groups*4*kvarn_slice_bytes(h.v_bits));
}
}

size_t kv_ext_snapshot_bytes(const QsaExtState& s, int64_t n) {
    return bytes(header(s,n));
}

bool kv_ext_save(const QsaExtState& s, int64_t n, std::vector<uint8_t>& data, std::string& err) {
    if (n!=s.committed_tokens || n!=s.end) {
        err="extended KV snapshot requires the committed frontier";
        return false;
    }
    const auto h=header(s,n);
    data.resize(bytes(h));
    std::memcpy(data.data(),&h,sizeof(h));
    return transfer(s,h,data.data()+sizeof(h),true,err);
}

bool kv_ext_restore(QsaExtState& s, int64_t n, const std::vector<uint8_t>& data, std::string& err, bool validate_only) {
    const auto h=header(s,n);
    if (n<0 || n>s.capacity || data.size()!=bytes(h) || std::memcmp(data.data(),&h,sizeof(h))) {
        err="extended KV snapshot version, format, length or ring geometry mismatch";
        return false;
    }
    if (validate_only) return true;
    if (!transfer(s,h,const_cast<uint8_t*>(data.data())+sizeof(h),false,err)) return false;
    s.committed_tokens=s.end=n;
    s.committed_groups=h.groups;
    s.ring_head=h.ring_head;
    return true;
}
}
