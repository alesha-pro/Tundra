#include "glimmer/draft/tree_plan.hpp"
#include "tundra/core/additive_cvec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using glimmer::draft::MAX_TREE_N;
using glimmer::draft::TreePlan;
using glimmer::draft::build_pastree_host;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void log_softmax_rows(const float* lattice, float* logp) {
    for (int r = 0; r < 15; ++r) {
        for (int p = 0; p < 16; ++p) {
            const float* src = lattice + r * 256 + p * 16;
            float* dst = logp + r * 256 + p * 16;
            float mx = src[0];
            for (int j = 1; j < 16; ++j) if (src[j] > mx) mx = src[j];
            float sum = 0.0f;
            for (int j = 0; j < 16; ++j) sum += std::exp(src[j] - mx);
            float lsum = std::log(sum);
            for (int j = 0; j < 16; ++j) dst[j] = (src[j] - mx) - lsum;
        }
    }
}

void verify_invariants(const TreePlan& plan, int anchor, int expected_n) {
    require(plan.count == expected_n, "unexpected TreePlan::count");
    require(plan.ids[0] == anchor, "root id mismatch");
    require(plan.parent[0] == -1, "root parent must be -1");
    require(plan.depth[0] == 0, "root depth must be 0");
    require(plan.anc_mask[0] == 1u, "root anc_mask must be 1");
    for (int u = 1; u < plan.count; ++u) {
        int p = int(plan.parent[u]);
        require(p >= 0 && p < u, "non-topological parent index");
        require(int(plan.depth[u]) == int(plan.depth[p]) + 1, "depth must equal parent depth + 1");
        require(int(plan.depth[u]) >= int(plan.depth[u - 1]), "depth must be monotonically non-decreasing");
        require(int(plan.depth[u]) <= 15, "depth exceeds 15");
        uint32_t expected_mask = plan.anc_mask[p] | (1u << u);
        require(plan.anc_mask[u] == expected_mask, "anc_mask mismatch");
    }
    for (int u = plan.count; u < MAX_TREE_N; ++u) {
        require(plan.parent[u] == -1 && plan.anc_mask[u] == 0u, "tail entries must be cleared");
    }
}

void test_peaked_chain() {
    int cands[15 * 16];
    float lattice[15 * 16 * 16];
    float logp[15 * 16 * 16];
    for (int r = 0; r < 15; ++r)
        for (int j = 0; j < 16; ++j)
            cands[r * 16 + j] = 1000 + r * 16 + j;
    for (int i = 0; i < 15 * 16 * 16; ++i) lattice[i] = -20.0f;
    // Strong chain following slot (r % 16) at each depth r.
    for (int r = 0; r < 15; ++r) {
        int prev_slot = (r == 0) ? 0 : ((r - 1) % 16);
        int next_slot = r % 16;
        lattice[r * 256 + prev_slot * 16 + next_slot] = 20.0f;
    }
    log_softmax_rows(lattice, logp);
    TreePlan plan{};
    build_pastree_host(42, cands, logp, 16, &plan);
    verify_invariants(plan, 42, 16);
    for (int u = 1; u < 16; ++u) {
        require(int(plan.depth[u]) == u, "peaked chain must reach depth 15");
        require(int(plan.parent[u]) == u - 1, "peaked chain parent mismatch");
        require(plan.ids[u] == cands[(u - 1) * 16 + ((u - 1) % 16)], "peaked chain token mismatch");
    }
}

void test_flat_fanout() {
    int cands[15 * 16];
    float lattice[15 * 16 * 16];
    float logp[15 * 16 * 16];
    for (int r = 0; r < 15; ++r)
        for (int j = 0; j < 16; ++j)
            cands[r * 16 + j] = 2000 + r * 16 + j;
    // Uniform scores everywhere => depth-1 has log(1/16) > depth-2 log(1/256),
    // so N=16 must pick root + 15 depth-1 children (slots 0..14 by tie-break).
    for (int i = 0; i < 15 * 16 * 16; ++i) lattice[i] = 0.0f;
    log_softmax_rows(lattice, logp);
    TreePlan plan{};
    build_pastree_host(7, cands, logp, 16, &plan);
    verify_invariants(plan, 7, 16);
    for (int u = 1; u < 16; ++u) {
        require(int(plan.depth[u]) == 1, "flat distribution must fan out at depth 1");
        require(int(plan.parent[u]) == 0, "flat distribution children must attach to root");
        require(plan.ids[u] == 2000 + (u - 1), "flat tie-break must pick slots 0..14 in order");
    }
}

void test_exact_tie_break_and_n32() {
    int cands[15 * 16];
    float lattice[15 * 16 * 16];
    float logp[15 * 16 * 16];
    for (int r = 0; r < 15; ++r)
        for (int j = 0; j < 16; ++j)
            cands[r * 16 + j] = 5000 + r * 16 + j;
    for (int i = 0; i < 15 * 16 * 16; ++i) lattice[i] = -30.0f;
    // Depth 1: slots 2 and 5 tie with probability ~0.5 each (logp = -log(2)).
    lattice[0 * 256 + 0 * 16 + 2] = 10.0f;
    lattice[0 * 256 + 0 * 16 + 5] = 10.0f;
    // Depth 2 from slot 2: slot 7 gets ~1.0 (logp ~ 0) => cumulative score = -log(2) (ties depth 1!).
    // Tie-break MUST pick depth-1 slot 5 BEFORE depth-2 child of slot 2!
    lattice[1 * 256 + 2 * 16 + 7] = 20.0f;
    // Depth 2 from slot 5: slot 3 gets ~1.0 (logp ~ 0).
    lattice[1 * 256 + 5 * 16 + 3] = 20.0f;
    log_softmax_rows(lattice, logp);

    TreePlan p16{};
    build_pastree_host(99, cands, logp, 16, &p16);
    verify_invariants(p16, 99, 16);
    // Node 1 must be slot 2 (depth 1), node 2 must be slot 5 (depth 1).
    require(p16.depth[1] == 1 && p16.ids[1] == cands[2], "tie-break node 1");
    require(p16.depth[2] == 1 && p16.ids[2] == cands[5], "tie-break node 2");
    // Depth-2 nodes: child of node 1 (slot 7) before child of node 2 (slot 3).
    require(p16.depth[3] == 2 && p16.parent[3] == 1 && p16.ids[3] == cands[16 + 7], "tie-break node 3");
    require(p16.depth[4] == 2 && p16.parent[4] == 2 && p16.ids[4] == cands[16 + 3], "tie-break node 4");

    TreePlan p32{};
    build_pastree_host(99, cands, logp, 32, &p32);
    verify_invariants(p32, 99, 32);
}

void test_random_lattices() {
    std::mt19937 rng(1234567u);
    std::normal_distribution<float> norm(0.0f, 3.0f);
    int cands[15 * 16];
    float lattice[15 * 16 * 16];
    float logp[15 * 16 * 16];
    for (int tc = 0; tc < 200; ++tc) {
        for (int r = 0; r < 15; ++r)
            for (int j = 0; j < 16; ++j)
                cands[r * 16 + j] = 100 + r * 32 + j;
        for (int i = 0; i < 15 * 16 * 16; ++i) lattice[i] = norm(rng);
        log_softmax_rows(lattice, logp);
        TreePlan p16{}, p32{};
        build_pastree_host(tc + 1, cands, logp, 16, &p16);
        build_pastree_host(tc + 1, cands, logp, 32, &p32);
        verify_invariants(p16, tc + 1, 16);
        verify_invariants(p32, tc + 1, 32);
    }
}

void test_degenerate_nonfinite_rows() {
    std::vector<int> cands(15 * 16);
    for (int r = 0; r < 15; ++r)
        for (int j = 0; j < 16; ++j)
            cands[r * 16 + j] = 2000 + r * 32 + j;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;

    // Single NaN at slot 1 must not hide a strong finite candidate at slot 15.
    std::vector<float> logp(15 * 16 * 16, -5.0f);
    logp[1] = qnan;
    logp[15] = -0.01f;
    TreePlan p1{}, p2{};
    build_pastree_host(99, cands.data(), logp.data(), 16, &p1);
    build_pastree_host(99, cands.data(), logp.data(), 16, &p2);
    verify_invariants(p1, 99, 16);
    require(p1.ids[1] == cands[15], "strong finite slot 15 must beat NaN slot 1");
    for (int u = 0; u < 16; ++u) {
        require(p1.ids[u] == p2.ids[u] && p1.parent[u] == p2.parent[u] &&
                p1.depth[u] == p2.depth[u] && p1.anc_mask[u] == p2.anc_mask[u],
                "degenerate selector must be deterministic");
    }

    // All-NaN, all--Inf, and +Inf rows must still satisfy every tree invariant.
    for (float fill : {qnan, ninf, pinf}) {
        std::fill(logp.begin(), logp.end(), fill);
        TreePlan p{};
        build_pastree_host(123, cands.data(), logp.data(), 16, &p);
        verify_invariants(p, 123, 16);
    }
}

void test_cvec_deadline_mid_round_window() {
    auto window_active = [](const tundra::core::ReasoningGate& gate, int max_new, int spec_w) {
        if (gate.deadline_in_progress()) return true;
        if (!gate.enabled() || gate.active_alpha() == 0.0f || gate.deadline_remaining() <= 0 ||
            gate.telemetry().deadline_forced != 0)
            return false;
        const int64_t exit_len = static_cast<int64_t>(gate.exit_sequence_len());
        if (max_new <= 0 || exit_len <= 0) return false;
        const int64_t trigger = (std::max)(static_cast<int64_t>(gate.deadline_remaining()), exit_len);
        const int64_t remaining = static_cast<int64_t>(max_new) - static_cast<int64_t>(gate.t_total());
        if (remaining < exit_len) return false;
        const int64_t before_trigger = (std::max<int64_t>)(0, remaining - trigger);
        return before_trigger <= static_cast<int64_t>((std::max)(spec_w, 1));
    };

    // Reproduce the four (max_tokens, deadline) budgets where reasoning opens inside round 1
    // (tokens 328, 19669, 200023 close the ATEM to=self header after first token 328).
    const int pairs[4][2] = {{9, 6}, {10, 7}, {16, 13}, {22, 19}};
    const int32_t prompt_tail[] = {200022, 140680}; // assistant role open, reasoning not yet open
    const int32_t model_stream[] = {328, 19669, 200023, 35581, 25129, 69259, 14675, 310, 13940};
    for (const auto& cfg : pairs) {
        const int max_tok = cfg[0];
        const int dline = cfg[1];
        tundra::core::ReasoningGate gate;
        gate.configure(tundra::core::ReasoningDialect::MuseAtem, tundra::core::CvecGateMode::Think,
                       2.5f, 0.25f, 0, dline, true, 0);
        gate.reset(max_tok);
        gate.ingest_prompt(prompt_tail, 2);
        require(!gate.in_reasoning(), "prompt must start outside reasoning");

        std::vector<int32_t> emitted;
        // First token (328): outside reasoning.
        int32_t forced = -1;
        bool trig = false;
        int32_t tok = model_stream[0];
        if (gate.poll_deadline_token(forced, trig)) tok = forced;
        gate.on_generated_token(tok);
        emitted.push_back(tok);

        // Before entering reasoning, near_deadline() is false, but window_active MUST be true!
        require(!gate.near_deadline(16), "baseline near_deadline is false outside reasoning");
        require(window_active(gate, max_tok, 16), "deadline window must activate even outside reasoning");

        for (int step = 1; step < max_tok; ++step) {
            const bool serial_step = window_active(gate, max_tok, 16);
            int32_t next_tok = model_stream[step < 9 ? step : 8];
            if (serial_step && gate.poll_deadline_token(forced, trig)) {
                next_tok = forced;
            }
            gate.on_generated_token(next_tok);
            emitted.push_back(next_tok);
        }
        require(gate.telemetry().deadline_forced == 1, "deadline must force exit");
        require(gate.telemetry().closed_cleanly == 1, "forced exit must close reasoning cleanly");
        require(gate.telemetry().t_think == 0, "forced exit must trigger before any thinking token");
        require(emitted[3] == 200007, "4th token must be forced Muse exit start (200007)");
        // On (22, 19), after the 6-token exit sequence finishes at token 9, speculation can resume.
        if (max_tok == 22) {
            require(!window_active(gate, max_tok, 16), "window must deactivate after forced exit finishes");
        }
    }

    // Long budget (2048, 64) must stay in speculative mode until remaining <= 64 + 16.
    tundra::core::ReasoningGate long_gate;
    long_gate.configure(tundra::core::ReasoningDialect::MuseAtem, tundra::core::CvecGateMode::Think,
                        2.5f, 0.25f, 0, 64, true, 0);
    long_gate.reset(2048);
    long_gate.ingest_prompt(prompt_tail, 2);
    require(!window_active(long_gate, 2048, 16), "long budget must not force serial early");

    // Gumbel u < 1.0 clamp at max 53-bit integer and z + T*G stability at T = 1e-310.
    auto gumbel_from_bits = [](uint64_t bits53) {
        double u = (double(bits53) + 0.5) * 0x1.0p-53;
        if (u >= 1.0) u = 0x1.fffffffffffffp-1;
        return -std::log(-std::log(u));
    };
    const double g_min = gumbel_from_bits(0ULL);
    const double g_max = gumbel_from_bits((1ULL << 53) - 1ULL);
    require(std::isfinite(g_min) && std::isfinite(g_max) && g_max > g_min, "Gumbel edge bounds must be finite");
    const double tiny_t = 1e-310;
    const double sc_top = 18.984478 + tiny_t * g_min;
    const double sc_low = 0.23134544 + tiny_t * g_max;
    require(std::isfinite(sc_top) && std::isfinite(sc_low) && sc_top > sc_low,
            "z + T*G must preserve argmax at T = 1e-310 without +Inf overflow");
}

void verify_reference_file(const std::string& path) {
    // Binary format: uint32 count, then per case:
    // int32 tree_n, int32 anchor, int32 cands[240], float32 logp[3840],
    // int32 expected_ids[32], int8 expected_parent[32], int8 expected_depth[32], uint32 expected_mask[32].
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot open reference binary: " + path);
    uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    require(bool(in) && count > 0, "empty reference binary");
    for (uint32_t tc = 0; tc < count; ++tc) {
        int32_t tree_n = 0, anchor = 0;
        int32_t cands[15 * 16];
        float logp[15 * 16 * 16];
        int32_t exp_ids[MAX_TREE_N];
        int8_t exp_parent[MAX_TREE_N];
        int8_t exp_depth[MAX_TREE_N];
        uint32_t exp_mask[MAX_TREE_N];
        in.read(reinterpret_cast<char*>(&tree_n), sizeof(tree_n));
        in.read(reinterpret_cast<char*>(&anchor), sizeof(anchor));
        in.read(reinterpret_cast<char*>(cands), sizeof(cands));
        in.read(reinterpret_cast<char*>(logp), sizeof(logp));
        in.read(reinterpret_cast<char*>(exp_ids), sizeof(exp_ids));
        in.read(reinterpret_cast<char*>(exp_parent), sizeof(exp_parent));
        in.read(reinterpret_cast<char*>(exp_depth), sizeof(exp_depth));
        in.read(reinterpret_cast<char*>(exp_mask), sizeof(exp_mask));
        require(bool(in), "truncated reference binary at case " + std::to_string(tc));

        TreePlan plan{};
        build_pastree_host(anchor, cands, logp, tree_n, &plan);
        verify_invariants(plan, anchor, tree_n);
        for (int u = 0; u < tree_n; ++u) {
            if (plan.ids[u] != exp_ids[u] || plan.parent[u] != exp_parent[u] ||
                plan.depth[u] != exp_depth[u] || plan.anc_mask[u] != exp_mask[u]) {
                throw std::runtime_error("reference mismatch at case " + std::to_string(tc) +
                                         " node " + std::to_string(u));
            }
        }
    }
    std::cout << "verified " << count << " reference cases with 0 diffs\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        static_assert(sizeof(TreePlan) == 324);
        test_peaked_chain();
        test_flat_fanout();
        test_exact_tie_break_and_n32();
        test_random_lattices();
        test_degenerate_nonfinite_rows();
        test_cvec_deadline_mid_round_window();
        if (argc == 3 && std::string(argv[1]) == "--verify-binary") {
            verify_reference_file(argv[2]);
        }
        std::cout << "PASS test_pastree\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL test_pastree: " << e.what() << "\n";
        return 1;
    }
}
