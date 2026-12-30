// SPDX-License-Identifier: MIT
// include/strata/artifact/fitq_json_string.hpp - Shared strict RFC 8259 JSON string decoder
// used by both the lightweight FITQ 2.0 probe (fitq_probe.hpp) and full manifest parser.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace strata::artifact::fitq {

namespace json_string_detail {

inline bool decode_hex4(std::string_view s, size_t pos, uint32_t& out) noexcept {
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

inline void append_utf8(std::string& dst, uint32_t cp) {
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

}  // namespace json_string_detail

// Decode a double-quoted RFC 8259 JSON string starting at s[pos].
// Advances pos past the closing '"' on success. If out != nullptr, stores the decoded UTF-8 string.
// If err != nullptr, records a diagnostic message on failure.
inline bool decode_json_string(std::string_view s, size_t& pos, std::string* out, std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (pos >= s.size() || s[pos] != '"') return fail("expected '\"'");
    ++pos;
    if (out) out->clear();
    while (pos < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[pos++]);
        if (c == '"') return true;
        if (c < 0x20u) return fail("unescaped control character in JSON string");
        if (c == '\\') {
            if (pos >= s.size()) return fail("truncated string escape");
            const char e = s[pos++];
            switch (e) {
                case '"':  if (out) out->push_back('"'); break;
                case '\\': if (out) out->push_back('\\'); break;
                case '/':  if (out) out->push_back('/'); break;
                case 'b':  if (out) out->push_back('\b'); break;
                case 'f':  if (out) out->push_back('\f'); break;
                case 'n':  if (out) out->push_back('\n'); break;
                case 'r':  if (out) out->push_back('\r'); break;
                case 't':  if (out) out->push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!json_string_detail::decode_hex4(s, pos, u1)) return fail("invalid \\uXXXX escape");
                    pos += 4;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (pos + 6 > s.size() || s[pos] != '\\' || s[pos + 1] != 'u') {
                            return fail("unpaired high surrogate");
                        }
                        uint32_t u2 = 0;
                        if (!json_string_detail::decode_hex4(s, pos + 2, u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                            return fail("invalid low surrogate");
                        }
                        pos += 6;
                        const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        if (out) json_string_detail::append_utf8(*out, cp);
                    } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        return fail("unpaired low surrogate");
                    } else {
                        if (out) json_string_detail::append_utf8(*out, u1);
                    }
                    break;
                }
                default:
                    return fail("unknown string escape");
            }
        } else if (out) {
            out->push_back(static_cast<char>(c));
        }
    }
    return fail("unterminated JSON string");
}

}  // namespace strata::artifact::fitq
