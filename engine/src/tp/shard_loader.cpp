// SPDX-License-Identifier: MIT
#include "strata/tp/shard_loader.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace strata::tp {
namespace {
size_t bytes(size_t n, size_t stride) {
    if (stride && n > std::numeric_limits<size_t>::max()/stride)
        throw std::overflow_error("TP tensor byte size");
    return n*stride;
}
}

Slice split(size_t elements, int rank, int ranks, size_t alignment) {
    if (rank < 0 || rank >= ranks || !alignment || elements%alignment)
        throw std::invalid_argument("invalid TP split");
    const size_t blocks = elements/alignment, each = blocks/ranks, tail = blocks%ranks;
    const size_t r = rank;
    return {(r*each + std::min(r,tail))*alignment, (each + (r < tail))*alignment};
}

Slice weighted_split(size_t elements, size_t alignment, Slice weight, size_t total, size_t phase) {
    if (!alignment || elements%alignment || phase >= total || weight.first > total ||
        weight.count > total-weight.first)
        throw std::invalid_argument("invalid TP weighted split");
    const size_t blocks=elements/alignment;
    if (blocks > (std::numeric_limits<size_t>::max()-phase)/total)
        throw std::overflow_error("TP weighted split");
    auto cut=[&](size_t p) { return ((blocks*p+phase)/total)*alignment; };
    const size_t first=cut(weight.first);
    return {first,cut(weight.first+weight.count)-first};
}

size_t row_bytes(int type, size_t cols) {
    size_t block = 256, size;
    switch (type) {
        case 0: return bytes(cols,4);
        case 1: case 30: return bytes(cols,2);
        case 2: case 20: block = 32; size = 18; break;
        case 3: block = 32; size = 20; break;
        case 6: block = 32; size = 22; break;
        case 7: block = 32; size = 24; break;
        case 39: block = 32; size = 17; break;
        case 8: block = 32; size = 34; break;
        case 10: size = 84; break;
        case 11: size = 110; break;
        case 12: size = 144; break;
        case 13: size = 176; break;
        case 14: size = 210; break;
        case 16: size = 66; break;
        case 17: size = 74; break;
        case 21: size = 110; break;
        case 18: size = 98; break;
        case 22: size = 82; break;
        case 23: size = 136; break;
        case 40: block = 64; size = 36; break;
        case 41: block = 128; size = 18; break;
        default: throw std::invalid_argument("unsupported TP tensor type");
    }
    if (cols%block) throw std::invalid_argument("TP slice splits a quantization block");
    return bytes(cols/block,size);
}

size_t copy_shard(void* dst, size_t capacity, const void* src, int type,
                  size_t rows, size_t cols, Axis axis, Slice s) {
    const bool outputs = axis == Axis::ColumnParallel;
    const size_t extent = outputs ? rows : cols;
    if (s.first > extent || s.count > extent-s.first)
        throw std::out_of_range("TP slice extent");
    const size_t stride = row_bytes(type,cols);
    bytes(rows,stride);
    const size_t begin = outputs ? s.first*stride : row_bytes(type,s.first);
    const size_t width = outputs ? stride : row_bytes(type,s.count);
    const size_t n = outputs ? s.count : rows;
    const size_t length = bytes(n,width);
    if (!length) return 0;
    if (!dst || !src || capacity < length) throw std::invalid_argument("invalid TP shard buffer");
    auto* out = static_cast<unsigned char*>(dst);
    const auto* in = static_cast<const unsigned char*>(src) + begin;
    if (width == stride) std::memcpy(out,in,length);
    else for (size_t i = 0; i < n; ++i) std::memcpy(out+i*width,in+i*stride,width);
    return length;
}
} // namespace strata::tp
