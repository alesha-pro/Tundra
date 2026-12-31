#include "tundra/specdec/adaptive_draft.hpp"
#include "tundra/specdec/corpus_ring.hpp"
#include <cstdio>
#include <limits>
#include <numeric>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    using namespace tundra::specdec;
    CHECK(std::abs(acceptance(0, .15f) - .080) < 1e-6);
    CHECK(acceptance(6, 1) == .954 && acceptance(0, 0) == 0);
    CHECK(acceptance(1, std::numeric_limits<float>::quiet_NaN()) == 0);
    float p[7] = {1, 1, 1, 1, 1, 1, 1};
    auto flat = [](int) { return 1.; };
    CHECK(draft_width(p, 32, flat) == 8);
    CHECK(draft_width(nullptr, 1, flat) == 1);
    for (int width = 1; width <= 8; ++width) {
        CHECK(draft_width(p, width, flat) == width);
        CHECK(draft_width(p, 8, [width](int t) { return t > width ? 100. : 1.; }) == width);
    }
    CHECK(draft_width(p, 8, [](int t) { return double(t); }) == 1);
    WidthCosts costs;
    costs.seed(8, 301.94, 169.84, 170.50);
    costs.seed(1, 53.9, 1.0, 54.0);
    CHECK(costs.measured(8) == 170.50 && costs.measured(1) == 53.9);
    costs.observe(8, 9000);
    CHECK(std::abs(costs.measured(8) - 187.55) < 1.e-6);
    costs.observe(8, std::numeric_limits<double>::infinity());
    costs.observe(8, -1);
    CHECK(std::abs(costs.measured(8) - 187.55) < 1.e-6);
    for (int i = 0; i < 24; ++i) costs.observe(8, 140);
    CHECK(std::abs(costs.measured(8) - 140) < 0.1);
    auto cold = [](int) { return 500.; };
    for (int i = 0; i < 100; ++i) costs.observe(1, 5);
    CHECK(costs.choose(p, 8, cold) == 8);
    CHECK(costs.choose(nullptr, 1, cold, 8) == 1);
    for (int ref = 1; ref <= 8; ++ref) CHECK(costs.choose(p, 8, cold, ref) == ref);
    float uncertain[7] = {.52f, .5f, .5f, .5f, .5f, .5f, .5f};
    CHECK(costs.choose(uncertain, 8, cold) < 3);
    CHECK(costs.choose(uncertain, 8, cold, 3) == 3);
    CHECK(costs.choose(uncertain, 4, cold, 8) == 3);
    CHECK(costs.choose(uncertain, 8, cold, 7) == 6);
    p[2] = 0;
    CHECK(draft_width(p, 8, flat) == 3);
    p[0] = .5f;
    CHECK(draft_width(p, 8, [](int t) { return t == 1 ? 1. : t == 2 ? 1.3 : 2.; }) == 2);

    DraftPicker picker;
    bool df2 = true;
    for (int i = 0; i < 12; ++i) df2 = picker.next(df2, 3, 5);
    CHECK(!df2 && picker.steps(true) == 12);
    for (int i = 0; i < 6; ++i) df2 = picker.next(df2, 1, 4);
    CHECK(df2 && picker.steps(false) == 6);
    CHECK(picker.next(true, 2, -1) && picker.steps(true) == 12);

    CorpusRing ring(48);
    int32_t a[32], b[32], out[8] = {};
    std::iota(a, a + 32, 10);
    std::iota(b, b + 32, 100);
    int match = 0;
    CHECK(!ring.propose(a, 12, 7, out, match));
    ring.remember(a, 24);
    CHECK(!ring.propose(a, 11, 7, out, match));
    CHECK(ring.propose(a, 12, 7, out, match) == 7 && match == 12 && out[6] == a[18]);
    ring.remember(b, 18);
    CHECK(ring.propose(a, 22, 7, out, match) == 2 && out[1] == a[23]);
    CHECK(!ring.propose(a, 24, 7, out, match));
    ring.remember(a, 28);
    CHECK(ring.propose(a, 15, 4, out, match) == 4 && match == 15 && out[3] == a[18]);
    CHECK(ring.propose(b, 12, 7, out, match) == 6);
    ring.observe(6, 1);
    for (int i = 0; i < 4; ++i) CHECK(!ring.propose(b, 12, 7, out, match));
    CHECK(ring.propose(b, 12, 1, out, match) == 1);
    ring.remember(a, 32);
    CHECK(!ring.propose(b, 12, 7, out, match));
    CorpusRing tiny(15);
    tiny.remember(a, 32);
    CHECK(tiny.propose(a, 31, 7, out, match) == 1 && match == 13 && out[0] == a[31]);
    CHECK(!tiny.propose(a, 20, 7, out, match));
    std::puts("adaptive draft and corpus ring passed");
}
