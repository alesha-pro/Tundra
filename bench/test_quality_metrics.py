# SPDX-License-Identifier: MIT
"""Tests of bench/quality_metrics.py on hand-made logits. No GPU, no network, no model.

    python3 -m unittest discover -s bench

Every metric test runs on the plain Python path, and again on the numpy path
when numpy is installed.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quality_metrics as qm  # noqa: E402
import tundra_bench as tb  # noqa: E402

LN = math.log
HAVE_NUMPY = qm._np is not None


def logits(*probs):
    """Logits of a distribution given as probabilities."""
    return [LN(p) for p in probs]


def two(p):
    return logits(p, 1.0 - p)


def dot(u, h):
    return math.fsum(x * y for x, y in zip(u, h))


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def write_npy(path, rows, descr="<f4"):
    """A version 1 .npy file written by hand, so the reader is not tested against itself."""
    head = "{'descr': '%s', 'fortran_order': False, 'shape': (%d, %d), }" % (descr, len(rows), len(rows[0]))
    head += " " * ((64 - (10 + len(head) + 1) % 64) % 64) + "\n"
    code = {"f2": "e", "f4": "f", "f8": "d"}[descr[1:]]
    body = b"".join(struct.pack("%s%d%s" % (descr[0], len(r), code), *r) for r in rows)
    Path(path).write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(head)) + head.encode("latin-1") + body)


def write_raw(path, rows):
    Path(path).write_bytes(b"".join(struct.pack("<%df" % len(r), *r) for r in rows))


def run_cli(*args):
    """(exit code, stdout, stderr) of quality_metrics.main."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = qm.main([str(a) for a in args])
    return code, out.getvalue(), err.getvalue()


def collapse_case(n=1000, broken=10, seed=3):
    """A build that is fine at 99% of the positions and swaps the top two tokens at 1%.

    The reference gives 0.6 to its top token and 0.2 to the next (a margin of ln 3 = 1.1 nat).
    At a broken position the candidate swaps the two: TV 0.4, KLD 0.4 * ln 3 = 0.44.
    Everywhere else the candidate differs by noise of 0.002 nat."""
    rng = random.Random(seed)
    base = logits(0.6, 0.2, *([0.2 / 14] * 14))
    ref, cand = [], []
    for t in range(n):
        ref.append(list(base))
        if t % (n // broken) == 0:
            cand.append([base[1], base[0]] + base[2:])
        else:
            cand.append([v + rng.uniform(-0.002, 0.002) for v in base])
    return ref, cand, [0] * n


class Statistics(unittest.TestCase):
    def test_nearest_rank_percentile(self):
        values = [float(i) for i in range(1, 101)]
        self.assertEqual([qm.percentile(values, q) for q in (0.5, 0.95, 0.99, 1.0)], [50.0, 95.0, 99.0, 100.0])
        self.assertEqual(qm.percentile([3.0, 1.0, 2.0], 0.5), 2.0)
        self.assertEqual(qm.percentile([7.0], 0.99), 7.0)
        self.assertIsNone(qm.percentile([], 0.5))

    def test_cvar_is_the_mean_of_the_worst_share(self):
        values = [i / 1000.0 for i in range(1, 1001)]
        self.assertAlmostEqual(qm.cvar(values, 0.01), sum(range(991, 1001)) / 10 / 1000.0, places=15)
        self.assertAlmostEqual(qm.cvar(values, 0.10), sum(range(901, 1001)) / 100 / 1000.0, places=15)
        self.assertEqual(qm.cvar([0.1, 0.9, 0.5], 1.0), 0.5)

    def test_cvar_count_is_an_exact_ceiling(self):
        # 0.07 * 100 is 7.000000000000001 in binary floating point: the count must still be 7.
        self.assertEqual(math.ceil(0.07 * 100), 8)
        self.assertEqual(qm._rank(0.07, 100), 7)
        self.assertEqual(qm.cvar([float(i) for i in range(100)], 0.07), 96.0)
        self.assertEqual(qm._rank(0.10, 30), 3)
        self.assertEqual(qm._rank(0.10, 31), 4)
        self.assertEqual(qm._rank(0.01, 5), 1)
        self.assertEqual(qm._rank(0.01, 100), 1)
        self.assertEqual(qm._rank(0.01, 101), 2)
        values = [float(i) for i in range(30)]
        self.assertEqual(qm.cvar(values, 0.10), 28.0)
        self.assertEqual(qm.cvar([1.0, 5.0, 2.0], 0.01), 5.0)


class _MetricCases:
    """The analytical checks. A subclass picks the path with use_numpy."""
    use_numpy = False

    def score(self, ref, cand, targets=None, **more):
        return qm.compare_logits(ref, cand, targets, use_numpy=self.use_numpy, **more)

    def test_tv_and_kld_of_a_known_pair(self):
        got = self.score([logits(0.5, 0.3, 0.2)], [logits(0.2, 0.3, 0.5)])
        self.assertAlmostEqual(got["tv"]["mean"], 0.3, places=14)
        self.assertAlmostEqual(got["kld"]["mean"], 0.3 * LN(2.5), places=14)
        self.assertEqual((got["n_tokens"], got["vocab"], got["invalid_rows"]), (1, 3, 0))
        self.assertEqual(got["top1"], {"flips": 1, "flip_rate": 1.0, "agreement": 0.0})

    def test_a_constant_shift_changes_no_distribution(self):
        ref, cand = logits(0.5, 0.3, 0.2), [v + 7.0 for v in logits(0.2, 0.3, 0.5)]
        got = self.score([ref], [cand])
        self.assertAlmostEqual(got["tv"]["mean"], 0.3, places=13)
        self.assertAlmostEqual(got["kld"]["mean"], 0.3 * LN(2.5), places=13)
        self.assertAlmostEqual(got["max_abs_logit_diff"]["max"], 7.0 + LN(2.5), places=13)

    def test_identical_dumps_score_zero(self):
        rows = [[0.25, -1.5, 3.0, 0.0], [2.0, 2.0, -4.0, 1.0]]
        got = self.score(rows, [list(r) for r in rows])
        self.assertEqual((got["tv"]["max"], got["kld"]["max"], got["max_abs_logit_diff"]["max"]), (0.0, 0.0, 0.0))
        self.assertEqual((got["top1"]["flips"], got["top1"]["agreement"]), (0, 1.0))
        self.assertAlmostEqual(got["cosine_similarity"]["min"], 1.0, places=15)
        self.assertEqual(got["cvar"], {"cvar_10": 0.0, "cvar_10_tokens": 1, "cvar_1": 0.0, "cvar_1_tokens": 1})

    def test_tv_is_the_largest_shift_of_any_event(self):
        p, q = (0.4, 0.3, 0.2, 0.1), (0.1, 0.35, 0.15, 0.4)
        worst = max(abs(sum(p[i] - q[i] for i in event))
                    for size in range(5) for event in itertools.combinations(range(4), size))
        got = self.score([logits(*p)], [logits(*q)])
        self.assertAlmostEqual(got["tv"]["mean"], worst, places=14)
        self.assertAlmostEqual(worst, 0.35, places=14)

    def test_tv_spread_and_cvar_over_200_positions(self):
        # Two tokens, reference 0.5 / 0.5, candidate 0.5 + d / 0.5 - d: the TV is d = i / 1000.
        order = list(range(1, 201))
        random.Random(1).shuffle(order)
        got = self.score([two(0.5)] * 200, [two(0.5 + i / 1000.0) for i in order])
        tv, cv = got["tv"], got["cvar"]
        for key, want in (("mean", 0.1005), ("p50", 0.100), ("p95", 0.190), ("p99", 0.198), ("max", 0.200)):
            self.assertAlmostEqual(tv[key], want, places=13, msg=key)
        self.assertEqual((cv["cvar_10_tokens"], cv["cvar_1_tokens"]), (20, 2))
        self.assertAlmostEqual(cv["cvar_10"], sum(range(181, 201)) / 20 / 1000.0, places=13)   # 0.1905
        self.assertAlmostEqual(cv["cvar_1"], 0.1995, places=13)

    def test_dnll_and_ppl_on_the_real_next_token(self):
        ref, cand = logits(0.5, 0.3, 0.2), logits(0.2, 0.3, 0.5)
        got = self.score([ref, ref, ref], [cand, cand, cand], [0, 0, 2])["dnll"]
        self.assertEqual(got["n"], 3)
        self.assertAlmostEqual(got["mean"], (2 * LN(2.5) - LN(2.5)) / 3, places=14)
        self.assertAlmostEqual(got["ppl_ref"], math.exp(-(2 * LN(0.5) + LN(0.2)) / 3), places=12)
        self.assertAlmostEqual(got["ppl_cand"], math.exp(-(2 * LN(0.2) + LN(0.5)) / 3), places=12)

    def test_dnll_needs_targets(self):
        ref, cand = [logits(0.5, 0.3, 0.2)] * 2, [logits(0.2, 0.3, 0.5)] * 2
        self.assertIsNone(self.score(ref, cand)["dnll"])
        mixed = self.score(ref, cand, [None, 1])
        self.assertEqual((mixed["n_tokens"], mixed["dnll"]["n"]), (2, 1))
        self.assertAlmostEqual(mixed["dnll"]["mean"], 0.0, places=14)
        only = self.score(ref, cand, [None, 1], targets_only=True)
        self.assertEqual((only["n_tokens"], only["dnll"]["n"]), (1, 1))

    def test_confident_flips_at_one_nat(self):
        ref = [[1.0, 0.0, -5.0],     # margin exactly 1 nat, flipped: counts (the rule is >=)
               [0.5, 0.0, -5.0],     # margin 0.5 nat, flipped: a near tie, does not count
               [3.0, 0.0, -5.0],     # margin 3 nat, kept
               [2.0, 0.0, -5.0],     # margin 2 nat, flipped: counts
               [0.999, 0.0, -5.0]]   # just under 1 nat, flipped: does not count
        cand = [[0.0, 1.0, -5.0], [0.0, 0.5, -5.0], [3.0, 0.0, -5.0], [0.0, 2.0, -5.0], [0.0, 0.999, -5.0]]
        got = self.score(ref, cand)
        self.assertEqual(got["top1"]["flips"], 4)
        self.assertAlmostEqual(got["top1"]["agreement"], 0.2, places=15)
        self.assertEqual(got["confident_flips_1nat"], {"count": 2, "rate": 0.4, "confident_tokens": 3})

    def test_confident_flips_at_p90(self):
        ref = [two(0.95), two(0.85), two(0.95), two(0.60)]
        cand = [two(0.05), two(0.15), two(0.95), two(0.40)]
        got = self.score(ref, cand)
        self.assertEqual(got["top1"]["flips"], 3)
        self.assertEqual(got["confident_flips_p90"], {"count": 1, "rate": 0.25, "confident_tokens": 2})
        # p = 0.85 is a margin of ln(0.85 / 0.15) = 1.73 nat: sure by the margin rule, not by the 0.90 rule.
        self.assertEqual(got["confident_flips_1nat"], {"count": 2, "rate": 0.5, "confident_tokens": 3})

    def test_a_tie_goes_to_the_lowest_token(self):
        got = self.score([[1.0, 1.0, 0.0]], [[1.0, 1.0, 0.5]])
        self.assertEqual(got["top1"]["flips"], 0)
        self.assertEqual(got["confident_flips_1nat"]["confident_tokens"], 0)

    def test_minus_infinity_is_probability_zero(self):
        masked, flat = [0.0, 0.0, -math.inf], [0.0, 0.0, 0.0]
        got = self.score([masked], [flat])
        self.assertAlmostEqual(got["tv"]["mean"], 1.0 / 3.0, places=14)
        self.assertAlmostEqual(got["kld"]["mean"], LN(1.5), places=14)
        back = self.score([flat], [masked], [2])
        self.assertAlmostEqual(back["tv"]["mean"], 1.0 / 3.0, places=14)
        self.assertEqual((back["kld"]["mean"], back["dnll"]["mean"], back["invalid_rows"]), (math.inf, math.inf, 0))
        self.assertEqual(self.score([masked], [list(masked)])["max_abs_logit_diff"]["max"], 0.0)

    def test_nan_and_plus_infinity_rows_are_counted_not_scored(self):
        good = [0.5, 0.0, -1.0]
        ref = [good, good, good, good]
        cand = [good, [math.nan, 0.0, 0.0], [math.inf, 0.0, 0.0], [-math.inf] * 3]
        got = self.score(ref, cand)
        self.assertEqual((got["n_tokens"], got["invalid_rows"]), (1, 3))
        nothing = self.score([[math.nan, 0.0]], [[0.0, 0.0]])
        self.assertEqual((nothing["n_tokens"], nothing["invalid_rows"]), (0, 1))
        self.assertNotIn("tv", nothing)

    def test_dumps_that_do_not_line_up_are_refused(self):
        row = [0.0, 1.0, 2.0]
        for ref, cand, targets in (([row, row], [row], None), ([row], [row, row], None), ([row], [[0.0, 1.0]], None),
                                   ([[1.0]], [[1.0]], None), ([row], [row], [3]), ([row], [row], [-1]),
                                   ([row], [row], [0, 1]), ([row, row], [row, row], [0])):
            with self.assertRaises(ValueError):
                self.score(ref, cand, targets)

    def test_low_mean_kld_hides_a_tail_collapse(self):
        ref, cand, targets = collapse_case()
        got = self.score(ref, cand, targets)
        # What a mean shows: nothing. KLD 0.0044, the PPL moves by about 1%, 99% top-1 agreement.
        self.assertLess(got["kld"]["mean"], 0.01)
        self.assertAlmostEqual(got["kld"]["mean"], 10 * 0.4 * LN(3) / 1000, places=5)
        self.assertLess(got["dnll"]["mean"], 0.012)
        self.assertLess(got["dnll"]["ppl_cand"] / got["dnll"]["ppl_ref"], 1.012)
        self.assertLess(got["tv"]["mean"], 0.006)
        self.assertAlmostEqual(got["top1"]["agreement"], 0.99, places=12)
        # What the tail shows: the worst 1% of the positions lost 0.4 of their probability mass,
        # and all ten flips are on tokens the reference was sure of.
        self.assertEqual(got["cvar"]["cvar_1_tokens"], 10)
        self.assertAlmostEqual(got["cvar"]["cvar_1"], 0.4, places=12)
        self.assertGreater(got["cvar"]["cvar_10"], 0.04)
        self.assertEqual(got["confident_flips_1nat"], {"count": 10, "rate": 0.01, "confident_tokens": 1000})
        self.assertEqual(got["confident_flips_p90"]["count"], 0)     # 0.6 is under the 0.90 rule
        report = qm.build_report(got, limits={"kld_mean": 0.01}, use_numpy=self.use_numpy)
        self.assertTrue(report["passed"])                            # a mean-KLD gate lets it through
        report = qm.build_report(got, limits={"kld_mean": 0.01, "cvar_1": 0.05, "confident_flips": 0},
                                 use_numpy=self.use_numpy)
        self.assertFalse(report["passed"])
        self.assertEqual({g["name"]: g["passed"] for g in report["gates"]},
                         {"kld_mean": True, "cvar_1": False, "confident_flips": False})


class MetricsPython(_MetricCases, unittest.TestCase):
    use_numpy = False


@unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
class MetricsNumpy(_MetricCases, unittest.TestCase):
    use_numpy = True


class _LddCases:
    use_numpy = False

    def tokens(self, h_ref, h_cand, unembed, top_k=None):
        return qm.ldd_per_token(h_ref, h_cand, unembed, top_k, use_numpy=self.use_numpy)

    def summary(self, h_ref, h_cand, unembed, top_k=None):
        return qm.ldd_metrics(h_ref, h_cand, unembed, top_k, use_numpy=self.use_numpy)

    def test_radius_by_hand(self):
        # z = (2, 1, -2): the winner is token 0. Token 1 ties it at distance 1 / sqrt(2), token 2 at distance 2.
        unembed = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        (ldd, rho, winner), = self.tokens([[2.0, 1.0]], [[1.9, 1.0]], unembed)
        self.assertEqual(winner, 0)
        self.assertAlmostEqual(rho, 1.0 / math.sqrt(2.0), places=14)
        self.assertAlmostEqual(ldd, 0.1 * math.sqrt(2.0), places=13)
        self.assertEqual(self.tokens([[2.0, 1.0]], [[2.0, 1.0]], unembed)[0][0], 0.0)

    def worst_case(self, rng, size=40, dim=8):
        """A random head and state, the winner, its nearest rival and the unit step toward that rival."""
        unembed = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(size)]
        h_ref = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        z = [dot(u, h_ref) for u in unembed]
        a = argmax(z)
        radius = {j: (z[a] - z[j]) / math.dist(unembed[a], unembed[j]) for j in range(size) if j != a}
        rival = min(radius, key=radius.get)
        width = math.dist(unembed[a], unembed[rival])
        step = [(x - y) / width for x, y in zip(unembed[rival], unembed[a])]
        return unembed, h_ref, a, rival, radius[rival], step

    def test_ldd_099_keeps_the_token_and_101_flips_it(self):
        rng = random.Random(7)
        for _ in range(60):
            unembed, h_ref, a, rival, rho, step = self.worst_case(rng)
            inside = [h + 0.99 * rho * s for h, s in zip(h_ref, step)]
            outside = [h + 1.01 * rho * s for h, s in zip(h_ref, step)]
            (ldd_in, rho_in, win_in), (ldd_out, _, _) = self.tokens([h_ref, h_ref], [inside, outside], unembed)
            self.assertEqual(win_in, a)
            self.assertAlmostEqual(rho_in, rho, delta=1e-9 * rho)
            self.assertAlmostEqual(ldd_in, 0.99, places=9)
            self.assertAlmostEqual(ldd_out, 1.01, places=9)
            z_in, z_out = [dot(u, inside) for u in unembed], [dot(u, outside) for u in unembed]
            self.assertEqual(argmax(z_in), a)             # LDD < 1 on the worst direction: no flip
            self.assertGreater(z_out[rival], z_out[a])    # LDD > 1 on the worst direction: the rival wins
            self.assertNotEqual(argmax(z_out), a)
            got = self.summary([h_ref, h_ref], [inside, outside], unembed)
            self.assertEqual((got["frac_lt_1"], got["frac_ge_1"], got["guarantee"], got["rho_mode"]),
                             (0.5, 0.5, True, "exact"))
            self.assertAlmostEqual(got["max"], 1.01, places=9)
            self.assertAlmostEqual(got["mean"], 1.0, places=9)

    def test_ldd_below_one_never_flips_in_any_direction(self):
        rng = random.Random(11)
        for _ in range(40):
            unembed, h_ref, a, _, rho, _ = self.worst_case(rng, size=30, dim=6)
            moved = []
            for _ in range(25):
                step = [rng.gauss(0.0, 1.0) for _ in h_ref]
                scale = rng.uniform(0.0, 0.999) * rho / math.sqrt(sum(s * s for s in step))
                moved.append([h + scale * s for h, s in zip(h_ref, step)])
            for (ldd, _, winner), h_cand in zip(self.tokens([h_ref] * 25, moved, unembed), moved):
                self.assertLess(ldd, 1.0)
                self.assertEqual(winner, a)
                self.assertEqual(argmax([dot(u, h_cand) for u in unembed]), a)

    def test_top_k_is_a_lower_bound_and_says_so(self):
        # Token 1 has the higher logit, but the boundary with token 2 is nearer:
        # (2 - 1) / |(2,0) - (1,0)| = 1 against (2 - 0.9) / |(2,0) - (0,0.9)| = 0.5016.
        unembed, h_ref = [[2.0, 0.0], [1.0, 0.0], [0.0, 0.9]], [1.0, 1.0]
        near = 1.1 / math.hypot(2.0, 0.9)
        step = [-2.0 / math.hypot(2.0, 0.9), 0.9 / math.hypot(2.0, 0.9)]
        h_cand = [h + 0.7 * s for h, s in zip(h_ref, step)]
        exact = self.summary([h_ref], [h_cand], unembed)
        top1 = self.summary([h_ref], [h_cand], unembed, top_k=1)
        self.assertEqual((exact["rho_mode"], exact["top_k"], exact["guarantee"]), ("exact", None, True))
        self.assertEqual((top1["rho_mode"], top1["top_k"], top1["guarantee"]), ("top_k", 1, False))
        self.assertAlmostEqual(exact["max"], 0.7 / near, places=12)      # 1.395: a flip is possible
        self.assertAlmostEqual(top1["max"], 0.7, places=12)              # the subset missed the near rival
        self.assertEqual((exact["frac_ge_1"], top1["frac_ge_1"]), (1.0, 0.0))
        self.assertEqual(argmax([dot(u, h_cand) for u in unembed]), 2)   # and the token did flip
        # A subset that holds every rival is the exact radius again.
        full = self.summary([h_ref], [h_cand], unembed, top_k=2)
        self.assertEqual((full["rho_mode"], full["top_k"], full["guarantee"]), ("exact", None, True))
        self.assertAlmostEqual(full["max"], exact["max"], places=12)
        with self.assertRaises(ValueError):
            self.summary([h_ref], [h_cand], unembed, top_k=0)

    def test_equal_output_rows_and_exact_ties(self):
        # Row 2 repeats the winner's row: there is no boundary between the two, so it is skipped.
        unembed = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
        got = self.summary([[2.0, 1.0]], [[1.9, 1.0]], unembed)
        self.assertEqual((got["degenerate_pairs"], got["guarantee"]), (1, True))
        self.assertAlmostEqual(got["max"], 0.1 * math.sqrt(2.0), places=13)
        # Two different rows with the same logit: the state sits on the boundary, so rho is 0.
        (still, rho, _), (moved, _, _) = self.tokens([[1.0, 1.0]] * 2, [[1.0, 1.0], [1.0, 1.5]], unembed[:2])
        self.assertEqual((still, rho, moved), (0.0, 0.0, math.inf))

    def test_bad_states_are_counted_not_scored(self):
        unembed = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        got = self.summary([[2.0, 1.0], [2.0, 1.0], [math.nan, 1.0]],
                           [[1.9, 1.0], [math.nan, 1.0], [2.0, 1.0]], unembed)
        self.assertEqual((got["n_tokens"], got["invalid_rows"]), (1, 2))
        self.assertEqual(self.summary([], [], unembed)["n_tokens"], 0)
        with self.assertRaises(ValueError):
            self.summary([[2.0, 1.0]], [], unembed)


class LddPython(_LddCases, unittest.TestCase):
    use_numpy = False


@unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
class LddNumpy(_LddCases, unittest.TestCase):
    use_numpy = True

    def test_nearly_equal_rows_keep_their_digits(self):
        # ||u_a||^2 + ||u_j||^2 - 2 u_a.u_j cancels to nothing here; the direct difference must be used.
        unembed = [[1000.0, 1000.0], [1000.0, 1000.0 - 1e-7], [0.0, 0.0]]
        (_, rho, winner), = self.tokens([[1.0, 1.0]], [[1.0, 1.0]], unembed)
        (_, want, _), = qm.ldd_per_token([[1.0, 1.0]], [[1.0, 1.0]], unembed, use_numpy=False)
        self.assertEqual(winner, 0)
        self.assertAlmostEqual(rho, want, delta=1e-9 * want)


def assert_same(case, one, two, path="result"):
    """Two results agree: counts exactly, floats to 1e-9 relative."""
    case.assertEqual(type(one), type(two), path)
    if isinstance(one, dict):
        case.assertEqual(sorted(one), sorted(two), path)
        for key in one:
            assert_same(case, one[key], two[key], "%s.%s" % (path, key))
    elif isinstance(one, (list, tuple)):
        case.assertEqual(len(one), len(two), path)
        for index, (x, y) in enumerate(zip(one, two)):
            assert_same(case, x, y, "%s[%d]" % (path, index))
    elif isinstance(one, float) and math.isfinite(one):
        case.assertTrue(math.isclose(one, two, rel_tol=1e-9, abs_tol=1e-12), "%s: %r != %r" % (path, one, two))
    else:
        case.assertEqual(one, two, path)


@unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
class FallbackParity(unittest.TestCase):
    """The plain Python path and the numpy path give the same numbers."""

    def test_logit_metrics(self):
        rng = random.Random(5)
        ref = [[struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 3.0)))[0] for _ in range(257)] for _ in range(60)]
        cand = [[v + rng.gauss(0.0, 0.4) for v in row] for row in ref]
        cand[7] = [-v for v in ref[7]]
        ref[9][3] = cand[9][5] = -math.inf
        cand[11][0] = math.nan
        targets = [rng.randrange(257) if t % 5 else None for t in range(60)]
        for only in (False, True):
            slow = qm.compare_logits(ref, cand, targets, use_numpy=False, targets_only=only)
            fast = qm.compare_logits(ref, cand, targets, use_numpy=True, targets_only=only)
            self.assertEqual(slow["invalid_rows"], 1 if not only else int(targets[11] is not None))
            self.assertGreater(slow["top1"]["flips"], 0)
            assert_same(self, slow, fast)

    def test_ldd(self):
        rng = random.Random(6)
        unembed = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(90)]
        unembed[40] = list(unembed[3])
        h_ref = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(33)]
        h_cand = [[v + rng.gauss(0.0, 0.05) for v in row] for row in h_ref]
        for top_k in (None, 1, 8, 500):
            slow = qm.ldd_metrics(h_ref, h_cand, unembed, top_k, use_numpy=False)
            fast = qm.ldd_metrics(h_ref, h_cand, unembed, top_k, use_numpy=True)
            assert_same(self, slow, fast)
            assert_same(self, qm.ldd_per_token(h_ref, h_cand, unembed, top_k, use_numpy=False),
                        qm.ldd_per_token(h_ref, h_cand, unembed, top_k, use_numpy=True))

    def test_array_inputs(self):
        np = qm._np
        ref = np.array([[0.5, 0.0, -1.0], [2.0, 1.0, 0.0]], dtype=np.float32)
        cand = ref + np.float32(0.25) * np.array([[1, -1, 0], [-1, 1, 0]], dtype=np.float32)
        assert_same(self, qm.compare_logits(ref, cand, use_numpy=True),
                    qm.compare_logits(ref.tolist(), cand.tolist(), use_numpy=False))


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def rows(self, n, vocab, seed=0):
        rng = random.Random(seed)
        return [[rng.randrange(-40, 41) / 4.0 for _ in range(vocab)] for _ in range(n)]   # exact in float32

    def test_dump_ref_layout_as_the_engine_writes_it(self):
        # int32 n_tokens, int32 vocab, int32 tokens[n], float32 logits[n * vocab], written here byte by byte.
        tokens, rows = [5, 1, 3, 2], self.rows(4, 6)
        path = self.dir / "ref.bin"
        path.write_bytes(struct.pack("<2i", 4, 6) + struct.pack("<4i", *tokens)
                         + b"".join(struct.pack("<6f", *r) for r in rows))
        dump = qm.load_logits(path)
        self.assertEqual((dump.format, dump.tokens, dump.positions), ("dump-ref", tokens, [0, 1, 2, 3]))
        self.assertEqual((dump.matrix.n_rows, dump.matrix.n_cols), (4, 6))
        got = list(dump.rows())
        self.assertEqual([list(r) for r, _ in got], rows)
        self.assertEqual([t for _, t in got], [1, 3, 2, None])   # row r predicts token r + 1; the last has none
        self.assertEqual(dump.public()["n_tokens"], 4)
        self.assertIsNone(dump.public()["row_selection"])

    def test_dump_ref_row_selected_layout(self):
        # int32 -n_tokens, int32 vocab, int32 tail, int32 stride, tokens, then only the selected rows.
        tokens = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
        rows = self.rows(2, 12, seed=1)
        path = self.dir / "sel.bin"
        path.write_bytes(struct.pack("<4i", -10, 12, 4, 2) + struct.pack("<10i", *tokens)
                         + b"".join(struct.pack("<12f", *r) for r in rows))
        dump = qm.load_logits(path)
        # The last position with a next token is 8; the last 4 are 5..8; every second one: 5 and 7.
        self.assertEqual((dump.format, dump.positions), ("dump-ref", [5, 7]))
        self.assertEqual([(list(r), t) for r, t in dump.rows()], [(rows[0], 3), (rows[1], 1)])
        self.assertEqual(dump.public()["row_selection"], {"tail": 4, "stride": 2})
        self.assertEqual(qm.dump_ref_rows(10, 4, 2), [5, 7])
        self.assertEqual(qm.dump_ref_rows(10, 100, 1), list(range(9)))
        self.assertEqual(qm.dump_ref_rows(10, 3, 5), [6])
        self.assertEqual(qm.dump_ref_rows(4), [0, 1, 2, 3])

    def test_dump_ref_round_trip(self):
        tokens = [3, 1, 4, 1, 5, 9, 2, 6]
        for tail, stride in ((0, 1), (5, 1), (6, 3), (50, 2)):
            rows = self.rows(len(qm.dump_ref_rows(8, tail, stride)), 7, seed=tail)
            path = self.dir / ("rt-%d-%d.bin" % (tail, stride))
            qm.write_dump_ref(path, tokens, rows, tail, stride)
            head = struct.unpack("<2i", path.read_bytes()[:8])
            self.assertEqual(head, (-8, 7) if tail else (8, 7))
            dump = qm.load_logits(path)
            self.assertEqual((dump.format, dump.tokens), ("dump-ref", tokens))
            self.assertEqual(dump.positions, qm.dump_ref_rows(8, tail, stride))
            self.assertEqual([list(r) for r, _ in dump.rows()], rows)
            self.assertEqual([t for _, t in dump.rows()],
                             [tokens[p + 1] if p + 1 < 8 else None for p in dump.positions])
            self.assertEqual(qm.load_logits(path, "dump-ref", 7).tokens, tokens)
        with self.assertRaises(ValueError):
            qm.write_dump_ref(self.dir / "bad.bin", tokens, self.rows(3, 7))
        with self.assertRaises(ValueError):
            qm.write_dump_ref(self.dir / "bad.bin", [1], self.rows(1, 7))

    def test_damaged_dump_ref_is_not_taken_for_one(self):
        path = self.dir / "cut.bin"
        qm.write_dump_ref(path, [1, 2, 3], self.rows(3, 5))
        whole = path.read_bytes()
        path.write_bytes(whole[:-4])
        for fmt, vocab in (("auto", None), ("dump-ref", None), ("auto", 5)):
            with self.assertRaises(ValueError):
                qm.load_logits(path, fmt, vocab)
        path.write_bytes(whole)
        with self.assertRaises(ValueError):
            qm.load_logits(path, "dump-ref", 6)
        with self.assertRaises(ValueError):
            qm.load_logits(self.dir / "missing.bin")
        with self.assertRaises(ValueError):
            qm.load_logits(path, "csv")

    def test_raw_float32(self):
        rows = self.rows(3, 5, seed=2)
        path = self.dir / "kld_logits.bin"
        write_raw(path, rows)
        with self.assertRaises(ValueError):
            qm.load_logits(path)                       # no header: the vocabulary must be given
        with self.assertRaises(ValueError):
            qm.load_logits(path, vocab=4)              # 60 bytes are not rows of 4
        dump = qm.load_logits(path, vocab=5)
        self.assertEqual((dump.format, dump.tokens), ("raw", None))
        self.assertEqual([(list(r), t) for r, t in dump.rows()], [(r, None) for r in rows])
        dump.targets = [4, None, 0]
        self.assertEqual([t for _, t in dump.rows()], [4, None, 0])
        dump.targets = [4, 0]
        with self.assertRaises(ValueError):
            list(dump.rows())

    def test_a_raw_file_that_looks_like_a_huge_header_is_still_raw(self):
        # The first float32 of a raw dump, read as a token count, can be in the billions.
        for head in (struct.pack("<4i", 2 ** 31 - 1, 5, 0, 0), struct.pack("<4i", 1 - 2 ** 31, 5, 2 ** 31 - 1, 1)):
            path = self.dir / "big.f32"
            path.write_bytes(head + struct.pack("<4f", 0.0, 1.0, 2.0, 3.0))
            self.assertIsNone(qm._dump_ref_header(path))
            dump = qm.load_logits(path, vocab=4)
            self.assertEqual((dump.format, dump.matrix.n_rows), ("raw", 2))

    def write_tf(self, path, rows, top):
        """<id>.tf.bin as q4lite writes it: the top `top` logits of each row, highest first, ties by lower id."""
        order = [sorted(range(len(r)), key=lambda i, r=r: (-r[i], i))[:top] for r in rows]
        lse = [LN(sum(math.exp(v) for v in r)) for r in rows]
        Path(path).write_bytes(struct.pack("<2i", len(rows), top)
                               + b"".join(struct.pack("<%di" % top, *ids) for ids in order)
                               + b"".join(struct.pack("<%df" % top, *[r[i] for i in ids]) for r, ids in zip(rows, order))
                               + struct.pack("<%df" % len(rows), *lse))

    def test_q4lite_teacher_forced_file(self):
        rows = self.rows(4, 7, seed=6)
        path = self.dir / "job1.tf.bin"
        self.write_tf(path, rows, 7)
        dump = qm.load_logits(path)
        self.assertEqual((dump.format, dump.matrix.n_rows, dump.matrix.n_cols, dump.tokens), ("tf", 4, 7, None))
        self.assertEqual([(list(r), t) for r, t in dump.rows()], [(r, None) for r in rows])   # back in token order
        self.assertEqual(dump.public()["rows"], 4)
        got = qm.compare_dumps(dump, qm.load_logits(path, "tf", 7), use_numpy=False)
        self.assertEqual((got["n_tokens"], got["vocab"], got["tv"]["max"]), (4, 7, 0.0))
        with self.assertRaises(ValueError):
            qm.load_logits(path, "tf", 8)
        # The usual top-K file does not hold whole rows: it is refused, with the way out.
        self.write_tf(path, rows, 3)
        with self.assertRaises(ValueError) as stop:
            list(qm.load_logits(path).rows())
        self.assertIn("--top", str(stop.exception))
        path.write_bytes(path.read_bytes()[:-4])
        for fmt in ("auto", "tf"):
            with self.assertRaises(ValueError):
                qm.load_logits(path, fmt)

    def test_npy(self):
        rows = self.rows(3, 4, seed=3)
        for descr in ("<f4", "<f8", ">f4", ">f8", "<f2"):
            path = self.dir / ("m-%s-%s.npy" % (descr[1:], "le" if descr[0] == "<" else "be"))
            write_npy(path, rows, descr)
            dump = qm.load_logits(path)
            self.assertEqual(dump.format, "npy", descr)
            self.assertEqual([list(r) for r, _ in dump.rows()], rows, descr)
            self.assertEqual(len(qm.load_matrix(path)), 3)
        bad = self.dir / "int.npy"
        write_npy(bad, rows, "<f4")
        bad.write_bytes(bad.read_bytes().replace(b"<f4", b"<i4"))
        with self.assertRaises(ValueError):
            qm.load_logits(bad)

    @unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
    def test_npy_written_by_numpy(self):
        np = qm._np
        rows = self.rows(5, 9, seed=4)
        for dtype in (np.float16, np.float32, np.float64):
            np.save(self.dir / "np.npy", np.array(rows, dtype=dtype))
            dump = qm.load_logits(self.dir / "np.npy")
            self.assertEqual([list(r) for r, _ in dump.rows()], rows)
            self.assertEqual(dump.matrix.numpy().tolist(), rows)
        np.save(self.dir / "one.npy", np.array(rows[0], dtype=np.float32))
        self.assertEqual([list(r) for r, _ in qm.load_logits(self.dir / "one.npy").rows()], [rows[0]])

    def test_jsonl(self):
        path = self.dir / "rows.jsonl"
        path.write_text('[0.5, 0.25, -1]\n\n{"logits": [1, 2, 3], "target": 2}\n{"logits": [0, 0, 0]}\n', encoding="utf-8")
        dump = qm.load_logits(path)
        self.assertEqual(dump.format, "jsonl")
        self.assertEqual([(list(r), t) for r, t in dump.rows()],
                         [([0.5, 0.25, -1.0], None), ([1.0, 2.0, 3.0], 2), ([0.0, 0.0, 0.0], None)])
        path.write_text('{"scores": [1, 2]}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            list(qm.load_logits(path).rows())

    def test_targets_file(self):
        path = self.dir / "targets.txt"
        path.write_text("[3, null, 7]", encoding="utf-8")
        self.assertEqual(qm.read_targets(path), [3, None, 7])
        path.write_text("3, none\n7 11\n", encoding="utf-8")
        self.assertEqual(qm.read_targets(path), [3, None, 7, 11])
        path.write_text("5", encoding="utf-8")
        self.assertEqual(qm.read_targets(path), [5])
        for text in ("three", '{"a": 1}', "[[1]]"):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                qm.read_targets(path)

    def test_two_dumps_are_compared_like_the_engine_does(self):
        # The same sums as the engine's --kld-eval, written out here: rows 0 .. n - 2, target = tokens[r + 1].
        tokens, vocab = [2, 0, 3, 1, 4, 2], 5
        ref, cand = self.rows(6, vocab, seed=8), self.rows(6, vocab, seed=9)
        qm.write_dump_ref(self.dir / "a.bin", tokens, ref)
        qm.write_dump_ref(self.dir / "b.bin", tokens, cand)
        kld = nll_ref = nll_cand = 0.0
        hits = 0
        for r in range(5):
            norm_p = LN(sum(math.exp(v) for v in ref[r]))
            norm_q = LN(sum(math.exp(v) for v in cand[r]))
            kld += sum(math.exp(p - norm_p) * ((p - norm_p) - (q - norm_q)) for p, q in zip(ref[r], cand[r]))
            nll_ref -= ref[r][tokens[r + 1]] - norm_p
            nll_cand -= cand[r][tokens[r + 1]] - norm_q
            hits += argmax(ref[r]) == argmax(cand[r])
        for use_numpy in ([False, True] if HAVE_NUMPY else [False]):
            a, b = qm.load_logits(self.dir / "a.bin"), qm.load_logits(self.dir / "b.bin")
            got = qm.compare_dumps(a, b, use_numpy=use_numpy, targets_only=True)
            self.assertEqual(got["n_tokens"], 5)
            self.assertAlmostEqual(got["kld"]["mean"], kld / 5, places=12)
            self.assertAlmostEqual(got["dnll"]["mean"], (nll_cand - nll_ref) / 5, places=12)
            self.assertTrue(math.isclose(got["dnll"]["ppl_cand"], math.exp(nll_cand / 5), rel_tol=1e-12))
            self.assertAlmostEqual(got["top1"]["agreement"], hits / 5, places=15)
            # Without targets_only the last row is scored too; it has no next token, so dNLL keeps 5.
            every = qm.compare_dumps(a, b, use_numpy=use_numpy)
            self.assertEqual((every["n_tokens"], every["dnll"]["n"]), (6, 5))

    def test_dumps_of_different_tokens_are_refused(self):
        rows = self.rows(4, 5)
        qm.write_dump_ref(self.dir / "a.bin", [1, 2, 3, 4], rows)
        qm.write_dump_ref(self.dir / "b.bin", [1, 2, 3, 0], rows)
        qm.write_dump_ref(self.dir / "c.bin", [1, 2, 3, 4], rows[:2], tail=2)
        write_raw(self.dir / "d.bin", rows[:3])
        load = lambda name, vocab=None: qm.load_logits(self.dir / name, vocab=vocab)   # noqa: E731
        for other in (load("b.bin"), load("c.bin"), load("d.bin", 5)):
            with self.assertRaises(ValueError):
                qm.compare_dumps(load("a.bin"), other, use_numpy=False)
        (self.dir / "e.jsonl").write_text("".join(json.dumps({"logits": r, "target": 0}) + "\n" for r in rows),
                                          encoding="utf-8")
        with self.assertRaises(ValueError):          # the dump says the next token is 2, the JSONL says 0
            qm.compare_dumps(load("a.bin"), load("e.jsonl"), use_numpy=False)
        # A raw candidate takes the next tokens of the --dump-ref reference.
        write_raw(self.dir / "f.bin", rows)
        got = qm.compare_dumps(load("a.bin"), load("f.bin", 5), use_numpy=False)
        self.assertEqual((got["n_tokens"], got["dnll"]["n"], got["tv"]["max"]), (4, 3, 0.0))


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        ref, cand, tokens = collapse_case()              # row r predicts tokens[r + 1]: always token 0
        self.ref, self.cand = self.dir / "ref.bin", self.dir / "cand.bin"
        qm.write_dump_ref(self.ref, tokens, ref)
        qm.write_dump_ref(self.cand, tokens, cand)
        self.pair = ("--ref", self.ref, "--cand", self.cand)

    def test_no_gate_and_a_passing_gate_exit_0(self):
        code, out, _ = run_cli(*self.pair)
        self.assertEqual(code, 0)
        self.assertIn("result: no gate was set", out)
        code, out, _ = run_cli("--ref", self.ref, "--cand", self.ref, "--max-cvar1", 0, "--max-tv-mean", 0,
                               "--max-cvar10", 0, "--max-confident-flips", 0, "--max-kld-mean", 0)
        self.assertEqual(code, 0)
        self.assertIn("result: pass", out)

    def test_a_mean_kld_gate_passes_what_the_tail_gates_fail(self):
        code, out, _ = run_cli(*self.pair, "--max-kld-mean", 0.01)
        self.assertEqual(code, 0)
        self.assertIn("result: pass", out)
        for gate in (("--max-cvar1", 0.05), ("--max-confident-flips", 0), ("--max-cvar10", 0.01),
                     ("--max-tv-mean", 0.001), ("--max-kld-mean", 0.001)):
            code, out, _ = run_cli(*self.pair, "--max-kld-mean", 0.01, *gate)
            self.assertEqual(code, 1, gate)
            self.assertIn("result: FAIL", out)
        self.assertEqual(run_cli(*self.pair, "--max-cvar1", 0.41, "--max-confident-flips", 10)[0], 0)
        self.assertEqual(run_cli(*self.pair, "--max-cvar1", 0.39)[0], 1)
        self.assertEqual(run_cli(*self.pair, "--max-confident-flips", 9)[0], 1)

    def test_json_report(self):
        out_path = self.dir / "q.json"
        code, _, _ = run_cli(*self.pair, "--json", out_path, "--max-cvar1", 0.05, "--max-kld-mean", 0.01,
                             "--label", "tail collapse", "--targets-only")
        self.assertEqual(code, 1)
        report = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual((report["schema"], report["label"], report["passed"]), (qm.SCHEMA, "tail collapse", False))
        self.assertEqual([(g["name"], g["passed"]) for g in report["gates"]], [("cvar_1", False), ("kld_mean", True)])
        self.assertEqual((report["logits"]["n_tokens"], report["logits"]["dnll"]["n"]), (999, 999))
        self.assertEqual(report["logits"]["confident_flips_1nat"]["count"], 10)
        self.assertEqual((report["inputs"]["ref"]["format"], report["inputs"]["ref"]["rows"]), ("dump-ref", 1000))
        self.assertIn(report["backend"].split()[0], ("numpy", "python"))
        self.assertIsNone(report["ldd"])

    def test_markdown_report(self):
        code, out, _ = run_cli(*self.pair, "--markdown", "--max-confident-flips", 0)
        self.assertEqual(code, 1)
        self.assertTrue(out.startswith("# Tundra quality report\n"))
        self.assertIn("| CVaR 1% | 0.4 | mean TV of the worst 10 of 1000 positions |", out)
        self.assertIn("| confident flips (>= 1 nat) | 10 | 0 | FAIL |", out)
        self.assertIn("Result: FAIL.", out)
        self.assertTrue(out.isascii())

    def test_the_plain_python_path_can_be_forced(self):
        out_path = self.dir / "q.json"
        self.assertEqual(run_cli(*self.pair, "--no-numpy", "--json", out_path, "--max-cvar1", 0.05)[0], 1)
        self.assertEqual(json.loads(out_path.read_text(encoding="utf-8"))["backend"], "python")

    def test_a_broken_candidate_fails_without_any_limit(self):
        rows = [[0.5, 0.0, -1.0]] * 3
        write_raw(self.dir / "r.f32", rows)
        write_raw(self.dir / "c.f32", [rows[0], [math.nan, 0.0, 0.0], rows[2]])
        out_path = self.dir / "q.json"
        code, out, _ = run_cli("--ref", self.dir / "r.f32", "--cand", self.dir / "c.f32", "--vocab", 3, "--json", out_path)
        self.assertEqual(code, 1)
        self.assertIn("rows with a NaN or an infinity", out)
        self.assertEqual(json.loads(out_path.read_text(encoding="utf-8"))["logits"]["invalid_rows"], 1)
        # Every row broken: still a failed gate, not a usage error, and the JSON stays valid.
        write_raw(self.dir / "c.f32", [[math.nan, 0.0, 0.0]] * 3)
        code, out, _ = run_cli("--ref", self.dir / "r.f32", "--cand", self.dir / "c.f32", "--vocab", 3,
                               "--max-cvar1", 0.5, "--json", out_path, "--markdown")
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out_path.read_text(encoding="utf-8"))["passed"])
        # An infinite KLD is written as text, so the file is still JSON.
        write_raw(self.dir / "c.f32", [[0.5, -math.inf, -1.0]] * 3)
        code, _, _ = run_cli("--ref", self.dir / "r.f32", "--cand", self.dir / "c.f32", "--vocab", 3,
                             "--max-kld-mean", 1.0, "--json", out_path)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out_path.read_text(encoding="utf-8"))["logits"]["kld"]["max"], "inf")

    def test_input_that_cannot_be_used_exits_2(self):
        write_raw(self.dir / "r.f32", [[0.5, 0.0, -1.0]] * 3)
        for args in (("--ref", self.ref, "--cand", self.dir / "missing.bin"),
                     ("--ref", self.dir / "r.f32", "--cand", self.dir / "r.f32"),                  # raw needs --vocab
                     ("--ref", self.dir / "r.f32", "--cand", self.dir / "r.f32", "--vocab", 2),
                     ("--ref", self.ref, "--cand", self.dir / "r.f32", "--vocab", 3),               # 16 logits, not 3
                     (*self.pair, "--max-ldd", 1.0),                                               # LDD was not measured
                     (*self.pair, "--targets", self.dir / "missing.txt")):
            code, out, err = run_cli(*args)
            self.assertEqual((code, out), (2, ""), args)
            self.assertTrue(err.startswith("error: "), err)
        for args in ((), ("--ref", self.ref), ("--h-ref", self.ref), (*self.pair, "--format", "csv")):
            with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
                qm.main([str(a) for a in args])
            self.assertEqual(stop.exception.code, 2)

    def test_a_top_k_file_exits_2(self):
        rows = [[0.5, 0.0, -1.0, 2.0]] * 2
        path = self.dir / "job.tf.bin"
        ids = [3, 0, 1, 2]
        for top, want in ((4, 0), (2, 2)):
            path.write_bytes(struct.pack("<2i", 2, top) + struct.pack("<%di" % top, *ids[:top]) * 2
                             + struct.pack("<%df" % top, *[rows[0][i] for i in ids[:top]]) * 2 + struct.pack("<2f", 0.0, 0.0))
            code, _, err = run_cli("--ref", path, "--cand", path, "--max-cvar1", 0)
            self.assertEqual(code, want, err)

    def test_targets_file_gives_dnll_to_raw_dumps(self):
        rows = [logits(0.5, 0.3, 0.2)] * 2
        write_raw(self.dir / "r.f32", rows)
        write_raw(self.dir / "c.f32", [logits(0.2, 0.3, 0.5)] * 2)
        (self.dir / "t.txt").write_text("0 2\n", encoding="utf-8")
        out_path = self.dir / "q.json"
        base = ("--ref", self.dir / "r.f32", "--cand", self.dir / "c.f32", "--vocab", 3, "--json", out_path)
        self.assertEqual(run_cli(*base)[0], 0)
        self.assertIsNone(json.loads(out_path.read_text(encoding="utf-8"))["logits"]["dnll"])
        self.assertEqual(run_cli(*base, "--targets", self.dir / "t.txt")[0], 0)
        dnll = json.loads(out_path.read_text(encoding="utf-8"))["logits"]["dnll"]
        self.assertEqual(dnll["n"], 2)
        self.assertAlmostEqual(dnll["mean"], 0.0, places=6)

    def test_ldd_gate(self):
        unembed, h_ref = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], [2.0, 1.0]
        rho, step = 1.0 / math.sqrt(2.0), [-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]
        write_npy(self.dir / "u.npy", unembed, "<f8")
        write_npy(self.dir / "h.npy", [h_ref] * 2, "<f8")
        write_npy(self.dir / "in.npy", [[h + 0.99 * rho * s for h, s in zip(h_ref, step)]] * 2, "<f8")
        write_npy(self.dir / "out.npy", [h_ref, [h + 1.01 * rho * s for h, s in zip(h_ref, step)]], "<f8")
        out_path = self.dir / "q.json"
        base = ("--h-ref", self.dir / "h.npy", "--unembed", self.dir / "u.npy", "--json", out_path, "--max-ldd", 1.0)
        code, out, _ = run_cli(*base, "--h-cand", self.dir / "in.npy")
        self.assertEqual(code, 0)
        self.assertIn("LDD < 1", out)
        report = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertAlmostEqual(report["ldd"]["max"], 0.99, places=12)
        self.assertEqual((report["ldd"]["frac_lt_1"], report["ldd"]["guarantee"], report["logits"]), (1.0, True, None))
        code, _, _ = run_cli(*base, "--h-cand", self.dir / "out.npy")
        self.assertEqual(code, 1)
        report = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertAlmostEqual(report["ldd"]["max"], 1.01, places=12)
        self.assertEqual((report["ldd"]["frac_lt_1"], report["ldd"]["frac_ge_1"]), (0.5, 0.5))
        # The top-K subset is reported as a lower bound.
        code, out, _ = run_cli(*base, "--h-cand", self.dir / "out.npy", "--ldd-top-k", 1, "--markdown")
        self.assertEqual(code, 1)
        self.assertIn("it is a lower bound", out)
        # Raw float32 files need --hidden-dim, and all three must share it.
        write_raw(self.dir / "u.f32", unembed)
        write_raw(self.dir / "h.f32", [h_ref] * 2)
        raw = ("--h-ref", self.dir / "h.f32", "--h-cand", self.dir / "h.f32", "--unembed", self.dir / "u.f32")
        self.assertEqual(run_cli(*raw)[0], 2)
        self.assertEqual(run_cli(*raw, "--hidden-dim", 2, "--max-ldd", 0.0)[0], 0)
        write_npy(self.dir / "wide.npy", [[1.0, 0.0, 0.0]], "<f4")
        self.assertEqual(run_cli("--h-ref", self.dir / "h.npy", "--h-cand", self.dir / "h.npy",
                                 "--unembed", self.dir / "wide.npy")[0], 2)
        # Logits and LDD in one run: both parts are in the report.
        code, _, _ = run_cli(*self.pair, *base, "--h-cand", self.dir / "in.npy", "--max-confident-flips", 10)
        self.assertEqual(code, 0)
        report = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(sorted(g["name"] for g in report["gates"]), ["confident_flips", "ldd"])

    def test_as_a_script_and_as_a_tundra_bench_mode(self):
        pair = [str(a) for a in self.pair]
        for script, args, want in (("quality_metrics.py", [], 0), ("quality_metrics.py", ["--max-cvar1", "0.05"], 1),
                                   ("tundra_bench.py", ["quality"], 0),
                                   ("tundra_bench.py", ["quality", "--max-confident-flips", "0"], 1),
                                   ("tundra_bench.py", ["quality", "--max-kld-mean", "0.01"], 0)):
            head, tail = (args[:1], args[1:]) if args[:1] == ["quality"] else ([], args)
            done = subprocess.run([sys.executable, str(HERE / script)] + head + pair + tail,
                                  capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, want, (script, args, done.stderr))
            self.assertIn("CVaR 1%", done.stdout)
        done = subprocess.run([sys.executable, str(HERE / "tundra_bench.py"), "quality", "--ref", str(self.ref)],
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 2)
        self.assertIn("tundra_bench.py quality", done.stderr)
        # The mode is reached through main() too, and the speed suites still refuse a run with no target.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tb.main(["quality"] + pair + ["--max-cvar1", "0.05"]), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tb.main([]), 2)


if __name__ == "__main__":
    unittest.main()
