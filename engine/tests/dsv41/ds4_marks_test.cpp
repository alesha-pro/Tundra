// Host unit tests for ds4_marks.hpp restore-point selection (no GPU required).
#include "ds4_marks.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using strata::ds4::mark_plan;
    using strata::ds4::resolve_shared;

    // Explicit pin=N always wins over inferred shared=N.
    assert(resolve_shared(0, -1) == -1);
    assert(resolve_shared(0, 1200) == 1200);
    assert(resolve_shared(512, -1) == 512);
    assert(resolve_shared(512, 1200) == 512);
    assert(resolve_shared(256, 2000) == 256);

    // Explicit pin below the 256 floor is not silently replaced by inferred shared.
    assert(resolve_shared(128, 1200) == -1);
    assert(resolve_shared(128, -1) == -1);

    // mark_plan receives the winning explicit pin position and marks it shared.
    const auto cuts = mark_plan({}, resolve_shared(512, 1200), 0, 4096, 4, 16);
    assert(cuts.size() == 1);
    assert(cuts[0].pos == 512);
    assert(cuts[0].shared);

    std::puts("ds4_marks_test: OK");
    return 0;
}
