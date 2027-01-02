// SPDX-License-Identifier: MIT
// Host unit test for DS4_PROF env parsing (unset, empty, 0, non-zero).
#include "ds4_model.hpp"
#include <cstdio>
#include <cstdlib>

namespace {
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::abort();
    }
}
} // namespace

int main() {
    using strata::ds4::prof_env_enabled;
    check(!prof_env_enabled(nullptr), "unset DS4_PROF must be off");
    check(!prof_env_enabled(""), "empty DS4_PROF must be off");
    check(!prof_env_enabled("0"), "DS4_PROF=0 must be off");
    check(!prof_env_enabled("00"), "DS4_PROF=00 must be off");
    check(prof_env_enabled("1"), "DS4_PROF=1 must be on");
    check(prof_env_enabled("2"), "DS4_PROF=2 must be on");
    std::fprintf(stderr, "ds4_prof_env_test: ALL PASS\n");
    return 0;
}
