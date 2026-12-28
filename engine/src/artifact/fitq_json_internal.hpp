// SPDX-License-Identifier: MIT
// src/artifact/fitq_json_internal.hpp - Internal strict JSON DOM + canonical encoder + SHA-256 for FITQ readers.
// Private to src/artifact/fitq_reader.cpp and fitq_v1_deprecated.cpp.
#pragma once

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::artifact::fitq::internal {

// ---- Cleanroom FIPS 180-4 SHA-256 ----
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        total_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += len;
        if (buf_len_ > 0) {
            const size_t need = 64 - buf_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    std::array<uint8_t, 32> digest() noexcept {
        uint8_t pad[128]{};
        pad[0] = 0x80u;
        const uint64_t bit_len = total_ * 8ull;
        const size_t rem = buf_len_;
        const size_t pad_len = (rem < 56) ? (56 - rem) : (120 - rem);
        for (int i = 0; i < 8; ++i) {
            pad[pad_len + static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        }
        update(pad, pad_len + 8);
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

    std::string hex() noexcept {
        const auto d = digest();
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '\0');
        for (size_t i = 0; i < 32; ++i) {
            s[2 * i + 0] = kHex[d[i] >> 4];
            s[2 * i + 1] = kHex[d[i] & 0x0Fu];
        }
        return s;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

// ---- Strict JSON DOM with raw spans and exact integer/float distinction ----
struct JVal {
    enum Type : uint8_t { Null, Bool, Int, Float, Str, Array, Object };

    Type type = Null;
    bool b = false;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;  // sorted by UTF-8 / code point order for ASCII keys
    size_t raw_begin = 0;
    size_t raw_end = 0;

    bool is_null() const noexcept { return type == Null; }
    bool is_bool() const noexcept { return type == Bool; }
    bool is_int() const noexcept { return type == Int; }
    bool is_number() const noexcept { return type == Int || type == Float; }
    bool is_str() const noexcept { return type == Str; }
    bool is_arr() const noexcept { return type == Array; }
    bool is_obj() const noexcept { return type == Object; }

    double as_double() const noexcept { return type == Int ? static_cast<double>(i) : f; }

    const JVal* get(const std::string& k) const noexcept {
        if (type != Object) return nullptr;
        const auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JParser {
public:
    explicit JParser(std::string_view text) : s_(text) {}

    bool parse(JVal& out, std::string& err) {
        ws();
        if (!parse_val(out, 0)) {
            err = err_.empty() ? "invalid JSON" : err_;
            return false;
        }
        ws();
        if (p_ != s_.size()) {
            err = "trailing bytes after JSON at offset " + std::to_string(p_);
            return false;
        }
        return true;
    }

private:
    bool fail(std::string msg) {
        if (err_.empty()) err_ = std::move(msg);
        return false;
    }

    void ws() noexcept {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) ++p_;
    }

    static bool hex4(std::string_view s, size_t pos, uint32_t& out) noexcept {
        if (pos + 4 > s.size()) return false;
        uint32_t v = 0;
        for (size_t k = 0; k < 4; ++k) {
            const char c = s[pos + k];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(10 + c - 'A');
            else return false;
            v = (v << 4) | d;
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_str(std::string& out) {
        if (p_ >= s_.size() || s_[p_] != '"') return fail("expected '\"'");
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[p_++]);
            if (c == '"') return true;
            if (c < 0x20u) return fail("unescaped control character in JSON string");
            if (c == '\\') {
                if (p_ >= s_.size()) return fail("truncated string escape");
                const char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!hex4(s_, p_, u1)) return fail("invalid \\uXXXX escape");
                        p_ += 4;
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            if (p_ + 6 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u') {
                                return fail("unpaired high surrogate");
                            }
                            uint32_t u2 = 0;
                            if (!hex4(s_, p_ + 2, u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                                return fail("invalid low surrogate");
                            }
                            p_ += 6;
                            const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                            append_utf8(out, cp);
                        } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                            return fail("unpaired low surrogate");
                        } else {
                            append_utf8(out, u1);
                        }
                        break;
                    }
                    default:
                        return fail("unknown string escape");
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return fail("unterminated JSON string");
    }

    bool parse_num(JVal& v) {
        const size_t start = p_;
        bool is_float = false;
        if (p_ < s_.size() && s_[p_] == '-') ++p_;
        if (p_ >= s_.size()) return fail("truncated number");
        if (s_[p_] == '0') {
            ++p_;
        } else if (s_[p_] >= '1' && s_[p_] <= '9') {
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        } else {
            return fail("invalid number");
        }
        if (p_ < s_.size() && s_[p_] == '.') {
            is_float = true;
            ++p_;
            if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') return fail("invalid fraction");
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') return fail("invalid exponent");
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }
        const std::string token(s_.substr(start, p_ - start));
        if (!is_float) {
            char* endp = nullptr;
            errno = 0;
            const long long iv = std::strtoll(token.c_str(), &endp, 10);
            if (errno == 0 && endp == token.c_str() + token.size()) {
                v.type = JVal::Int;
                v.i = static_cast<int64_t>(iv);
                v.f = static_cast<double>(iv);
                return true;
            }
        }
        char* endp = nullptr;
        errno = 0;
        const double dv = std::strtod(token.c_str(), &endp);
        if (errno != 0 || endp != token.c_str() + token.size() || !std::isfinite(dv)) {
            return fail("non-finite or out-of-range JSON number");
        }
        v.type = JVal::Float;
        v.f = dv;
        return true;
    }

    bool parse_val(JVal& v, int depth) {
        if (depth > 64) return fail("JSON nesting too deep");
        ws();
        if (p_ >= s_.size()) return fail("unexpected end of JSON");
        v.raw_begin = p_;
        const char c = s_[p_];
        bool ok = false;
        if (c == '{') {
            ++p_;
            v.type = JVal::Object;
            ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
                v.raw_end = p_;
                return true;
            }
            while (true) {
                ws();
                std::string k;
                if (!parse_str(k)) return false;
                ws();
                if (p_ >= s_.size() || s_[p_] != ':') return fail("expected ':'");
                ++p_;
                JVal child;
                if (!parse_val(child, depth + 1)) return false;
                auto [it, inserted] = v.obj.emplace(std::move(k), std::move(child));
                if (!inserted) return fail("duplicate JSON key '" + it->first + "'");
                ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == '}') { ++p_; ok = true; break; }
                return fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            ++p_;
            v.type = JVal::Array;
            ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
                v.raw_end = p_;
                return true;
            }
            while (true) {
                JVal elem;
                if (!parse_val(elem, depth + 1)) return false;
                v.arr.push_back(std::move(elem));
                ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == ']') { ++p_; ok = true; break; }
                return fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.type = JVal::Str;
            ok = parse_str(v.s);
        } else if (c == 't' && s_.substr(p_, 4) == "true") {
            v.type = JVal::Bool;
            v.b = true;
            p_ += 4;
            ok = true;
        } else if (c == 'f' && s_.substr(p_, 5) == "false") {
            v.type = JVal::Bool;
            v.b = false;
            p_ += 5;
            ok = true;
        } else if (c == 'n' && s_.substr(p_, 4) == "null") {
            v.type = JVal::Null;
            p_ += 4;
            ok = true;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            ok = parse_num(v);
        } else {
            return fail(std::string("unexpected character '") + c + "' in JSON");
        }
        v.raw_end = p_;
        return ok;
    }

    std::string_view s_;
    size_t p_ = 0;
    std::string err_;
};

// Canonical ASCII JSON string encoding (FORMAT.md section 1.2).
inline void canon_escape_str(std::string& out, std::string_view s) {
    out.push_back('"');
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"') { out += "\\\""; ++i; }
        else if (c == '\\') { out += "\\\\"; ++i; }
        else if (c == '\b') { out += "\\b"; ++i; }
        else if (c == '\f') { out += "\\f"; ++i; }
        else if (c == '\n') { out += "\\n"; ++i; }
        else if (c == '\r') { out += "\\r"; ++i; }
        else if (c == '\t') { out += "\\t"; ++i; }
        else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
            ++i;
        } else if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
        } else {
            // Decode UTF-8 code point and emit ASCII \uXXXX (or surrogate pair)
            uint32_t cp = 0;
            size_t adv = 1;
            if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
                cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                adv = 2;
            } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
                cp = ((c & 0x0Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                adv = 3;
            } else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
                cp = ((c & 0x07u) << 18) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                adv = 4;
            }
            if (cp <= 0xFFFFu) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(cp));
                out += buf;
            } else {
                const uint32_t u = cp - 0x10000u;
                const uint32_t hi = 0xD800u + (u >> 10);
                const uint32_t lo = 0xDC00u + (u & 0x3FFu);
                char buf[16];
                std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", static_cast<unsigned>(hi), static_cast<unsigned>(lo));
                out += buf;
            }
            i += adv;
        }
    }
    out.push_back('"');
}

inline void canon_encode_val(std::string& out, const JVal& v) {
    switch (v.type) {
        case JVal::Null: out += "null"; break;
        case JVal::Bool: out += (v.b ? "true" : "false"); break;
        case JVal::Int: out += std::to_string(static_cast<long long>(v.i)); break;
        case JVal::Float: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.f);
            out += buf;
            break;
        }
        case JVal::Str: canon_escape_str(out, v.s); break;
        case JVal::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                canon_encode_val(out, v.arr[i]);
            }
            out.push_back(']');
            break;
        case JVal::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& [k, cv] : v.obj) {
                if (!first) out.push_back(',');
                first = false;
                canon_escape_str(out, k);
                out.push_back(':');
                canon_encode_val(out, cv);
            }
            out.push_back('}');
            break;
        }
    }
}

inline bool is_hex64(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline std::string f32_be_hex(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08x", static_cast<unsigned>(bits));
    return std::string(buf, 8);
}

}  // namespace strata::artifact::fitq::internal
