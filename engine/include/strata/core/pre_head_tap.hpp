// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace strata::core {

// Standalone diagnostic, one record per emitted prediction. Position and
// token identify the input row. Keep the same prefix, weights and mask in
// both runs. The pack path identifies the run, it is not a content hash.
struct PreHeadRow {
    int64_t pos = 0, token = 0;
    float temperature = 1, scale = 0;
    std::string branch, weights;
    std::vector<float> hidden;

    bool write(std::ostream& out) const {
        out << std::setprecision(std::numeric_limits<float>::max_digits10)
            << pos << ' ' << token << ' ' << temperature << ' ' << scale << ' '
            << branch << ' ' << std::quoted(weights) << ' ' << hidden.size();
        for (float v : hidden) {
            if (!std::isfinite(v)) return false;
            out << ' ' << v;
        }
        return bool(out << '\n');
    }

    bool read(std::istream& in) {
        size_t n;
        if (!(in >> pos >> token >> temperature >> scale >> branch >> std::quoted(weights) >> n) ||
            !n || n > (1u << 20)) return false;
        hidden.resize(n);
        for (float& v : hidden)
            if (!(in >> v) || !std::isfinite(v)) return false;
        return true;
    }

    bool matches(const PreHeadRow& other) const {
        return pos == other.pos && token == other.token && temperature == other.temperature &&
               scale == other.scale && branch == other.branch && weights == other.weights &&
               hidden.size() == other.hidden.size();
    }
};

}  // namespace strata::core
