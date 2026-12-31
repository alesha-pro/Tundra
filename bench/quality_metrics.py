#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Quality metrics for a quantized or modified build, computed from logit dumps.

Two builds read the same tokens (teacher forcing) and each writes the logits of
every position. This module compares the two dumps position by position:

  TV            total variation distance between the two next-token
                distributions, 0.5 * sum |p_ref - p_cand|, between 0 and 1. It is
                the largest change in the probability of any set of tokens.
  CVaR 10%, 1%  the mean TV of the worst 10% and the worst 1% of the positions
                (the worst ceil(alpha * N) of N). A mean hides a few broken
                positions; this does not.
  flips         positions where the top token changed. A confident flip is one
                where the reference was sure: its top-two logit margin was at
                least 1 nat, or its top probability was at least 0.90.
  LDD           how far the final hidden state moved, in units of the distance
                to the nearest decision boundary of the reference output matrix.
                Below 1 the top token cannot change. Needs hidden-state dumps.
  KLD, dNLL     KL(p_ref || p_cand), the change of the negative log-likelihood
                of the real next token, the largest logit difference and the
                cosine similarity of the logit rows, kept for comparison.

Definitions, for one position with reference logits z_ref and candidate logits
z_cand (softmax and every sum in float64):

  p = softmax(z_ref), q = softmax(z_cand), a = argmax(z_ref)
  TV    = 0.5 * sum_v |p(v) - q(v)|
  KLD   = sum_v p(v) * (log p(v) - log q(v))
  dNLL  = log p(target) - log q(target)
  rho   = min over j != a of (z_ref[a] - z_ref[j]) / ||u_a - u_j||
  LDD   = ||h_cand - h_ref|| / rho

with z_ref = U h_ref, where the rows u_v of U are the reference output
embeddings and h is the hidden state after the final norm. rho is the distance
from h_ref to the nearest boundary where another token ties the winner, so
LDD < 1 proves argmax(U h_cand) = a.

A percentile is the nearest rank: the ceil(q * N)-th smallest value.

Total variation and KL divergence (Kullback and Leibler, 1951) are textbook
definitions. CVaR is the conditional value at risk of Rockafellar and Uryasev
(2000), applied here to the per-position TV. The choice of this set (TV, CVaR
1% and 10%, LDD, confident flips at a 1 nat margin) follows the quality report
that the optiq project describes in public (github.com/srose69/optiq). This
file is written from the formulas above only and shares no code with it.

Standard library only. numpy is used when it is installed, which is much
faster on a full vocabulary; the plain Python path computes the same numbers
in float64, and the two agree to rounding. See bench/README.md for the file
formats and the gates.
"""
from __future__ import annotations

import argparse
import ast
import heapq
import json
import math
import operator
import platform
import struct
import sys
from array import array
from fractions import Fraction
from itertools import repeat, zip_longest
from pathlib import Path

try:  # optional fast path
    import numpy as _np
except Exception:  # not installed, or a broken install
    _np = None

SCHEMA = "tundra-quality/1"
INF = float("inf")
MARGIN_NATS = 1.0     # a confident reference: top-two logit margin of at least this
CONFIDENT_P = 0.90    # a confident reference: top probability of at least this
_MISSING = object()


def _want_numpy(use_numpy=None):
    if use_numpy is None:
        return _np is not None
    if use_numpy and _np is None:
        raise ValueError("numpy was asked for and is not installed")
    return bool(use_numpy)


# ---------------------------------------------------------------- statistics

def _rank(q, n):
    """ceil(q * n) in exact arithmetic, kept between 1 and n."""
    return max(1, min(n, math.ceil(Fraction(str(q)) * n)))


def percentile(values, q):
    """Nearest rank: the ceil(q * N)-th smallest value."""
    ordered = sorted(values)
    return ordered[_rank(q, len(ordered)) - 1] if ordered else None


def cvar(values, alpha):
    """The mean of the worst (largest) ceil(alpha * N) values."""
    worst = heapq.nlargest(_rank(alpha, len(values)), values)
    return math.fsum(worst) / len(worst) if worst else None


def _mean(values):
    return math.fsum(values) / len(values)


def _spread(values):
    return {"mean": _mean(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95),
            "p99": percentile(values, 0.99), "max": max(values)}


# ---------------------------------------------------------------- one position

def _log_softmax(z):
    """Stable log-softmax in float64. Raises ValueError for a row with a NaN, a
    +inf or no finite value. A -inf logit is a token of probability zero."""
    try:
        top = max(z)
        norm = top + math.log(math.fsum([math.exp(v - top) for v in z]))
    except (ValueError, OverflowError):
        raise ValueError("logits are not finite") from None
    if not math.isfinite(norm):
        raise ValueError("logits are not finite")
    return [v - norm for v in z]


def _score_row_py(z_ref, z_cand, target):
    try:
        lp, lq = _log_softmax(z_ref), _log_softmax(z_cand)
    except ValueError:
        return None
    p, q = [math.exp(v) for v in lp], [math.exp(v) for v in lq]
    tv = min(1.0, 0.5 * math.fsum([abs(x - y) for x, y in zip(p, q)]))
    kld = max(0.0, math.fsum([x * (lx - ly) for x, lx, ly in zip(p, lp, lq) if x > 0.0]))
    size = len(z_ref)
    a = max(range(size), key=z_ref.__getitem__)
    b = max(range(size), key=z_cand.__getitem__)
    second = max([v for i, v in enumerate(z_ref) if i != a], default=-INF)
    max_abs = max([abs(x - y) for x, y in zip(z_ref, z_cand) if x != y], default=0.0)
    cos = None
    try:
        dot = math.fsum(map(operator.mul, z_ref, z_cand))
        scale = math.sqrt(math.fsum([x * x for x in z_ref]) * math.fsum([y * y for y in z_cand]))
        if math.isfinite(dot) and math.isfinite(scale):
            cos = dot / scale if scale > 0.0 else float(max_abs == 0.0)
    except (ValueError, OverflowError):
        pass
    nll = (-lp[target], -lq[target]) if target is not None else (None, None)
    return tv, kld, a != b, z_ref[a] - second, p[a], max_abs, cos, nll[0], nll[1]


def _score_row_np(z_ref, z_cand, target):
    np = _np
    zr, zc = np.asarray(z_ref, dtype=np.float64), np.asarray(z_cand, dtype=np.float64)
    with np.errstate(all="ignore"):
        top_r, top_c = zr.max(), zc.max()
        norm_r = top_r + np.log(np.exp(zr - top_r).sum())
        norm_c = top_c + np.log(np.exp(zc - top_c).sum())
        if not (np.isfinite(norm_r) and np.isfinite(norm_c)):
            return None
        lp, lq = zr - norm_r, zc - norm_c
        p, q = np.exp(lp), np.exp(lq)
        tv = min(1.0, 0.5 * float(np.abs(p - q).sum()))
        kld = max(0.0, float(np.where(p > 0.0, p * (lp - lq), 0.0).sum()))
        a, b = int(zr.argmax()), int(zc.argmax())
        rest = zr.copy()
        rest[a] = -INF
        second = float(rest.max()) if rest.size > 1 else -INF
        max_abs = float(np.where(zr == zc, 0.0, np.abs(zr - zc)).max())
        dot, scale = float(zr @ zc), math.sqrt(float(zr @ zr) * float(zc @ zc))
    cos = None
    if math.isfinite(dot) and math.isfinite(scale):
        cos = dot / scale if scale > 0.0 else float(max_abs == 0.0)
    nll = (-float(lp[target]), -float(lq[target])) if target is not None else (None, None)
    return tv, kld, a != b, float(zr[a]) - second, float(p[a]), max_abs, cos, nll[0], nll[1]


# ---------------------------------------------------------------- a whole dump

def compare_logits(ref_rows, cand_rows, targets=None, use_numpy=None, targets_only=False):
    """Score two streams of full-vocabulary logit rows, position by position.

    ref_rows and cand_rows yield one row of logits per position. targets is an
    optional sequence with the real next token of each position, or None for a
    position that has none. With targets_only, positions without one are left out.
    A row with a NaN or a +inf is counted in invalid_rows and not scored.
    Raises ValueError when the streams do not line up."""
    def triples():
        given = iter(targets) if targets is not None else None
        for z_ref, z_cand in zip_longest(ref_rows, cand_rows, fillvalue=_MISSING):
            if z_ref is _MISSING or z_cand is _MISSING:
                raise ValueError("the reference and the candidate hold a different number of rows")
            target = next(given, _MISSING) if given is not None else None
            if target is _MISSING:
                raise ValueError("fewer target tokens than rows")
            yield z_ref, z_cand, target
        if given is not None and next(given, _MISSING) is not _MISSING:
            raise ValueError("more target tokens than rows")
    return _compare(triples(), use_numpy, targets_only)


def _compare(triples, use_numpy, targets_only):
    score = _score_row_np if _want_numpy(use_numpy) else _score_row_py
    rows, invalid, vocab = [], 0, None
    for index, (z_ref, z_cand, target) in enumerate(triples):
        if vocab is None:
            vocab = len(z_ref)
        if len(z_ref) != vocab or len(z_cand) != vocab or vocab < 2:
            raise ValueError("row %d: expected %s logits in both dumps, got %d and %d (at least 2 are needed)"
                             % (index, vocab, len(z_ref), len(z_cand)))
        if target is not None and not 0 <= target < vocab:
            raise ValueError("row %d: target token %d is outside the vocabulary of %d" % (index, target, vocab))
        if targets_only and target is None:
            continue
        row = score(z_ref, z_cand, target)
        if row is None:
            invalid += 1
        else:
            rows.append(row)
    return _summarize(rows, invalid, vocab)


def _summarize(rows, invalid, vocab):
    n = len(rows)
    out = {"n_tokens": n, "invalid_rows": invalid, "vocab": vocab}
    if not n:
        return out
    tv, kld = [r[0] for r in rows], [r[1] for r in rows]
    flips = sum(1 for r in rows if r[2])
    k10, k1 = _rank(0.10, n), _rank(0.01, n)
    out["tv"] = _spread(tv)
    out["cvar"] = {"cvar_10": cvar(tv, 0.10), "cvar_10_tokens": k10, "cvar_1": cvar(tv, 0.01), "cvar_1_tokens": k1}
    out["top1"] = {"flips": flips, "flip_rate": flips / n, "agreement": 1.0 - flips / n}
    for name, sure in (("confident_flips_1nat", [r[3] >= MARGIN_NATS for r in rows]),
                       ("confident_flips_p90", [r[4] >= CONFIDENT_P for r in rows])):
        count = sum(1 for r, s in zip(rows, sure) if s and r[2])
        out[name] = {"count": count, "rate": count / n, "confident_tokens": sum(sure)}
    out["kld"] = _spread(kld)
    out["max_abs_logit_diff"] = {"max": max(r[5] for r in rows), "mean": _mean([r[5] for r in rows])}
    cos = [r[6] for r in rows if r[6] is not None]
    out["cosine_similarity"] = {"mean": _mean(cos), "min": min(cos), "n": len(cos)} if cos else None
    # A target the reference gives probability zero has no finite NLL to compare with.
    nll = [(r[7], r[8]) for r in rows if r[7] is not None and math.isfinite(r[7])]
    out["dnll"] = None
    if nll:
        ref, cand = _mean([x for x, _ in nll]), _mean([y for _, y in nll])
        out["dnll"] = {"n": len(nll), "mean": cand - ref, "ppl_ref": _exp(ref), "ppl_cand": _exp(cand)}
    return out


def _exp(value):
    try:
        return math.exp(value)
    except OverflowError:
        return INF


# ---------------------------------------------------------------- LDD

def _dist(x, y):
    return math.sqrt(math.fsum([(a - b) ** 2 for a, b in zip(x, y)]))


def _ldd_value(moved, rho):
    if not (math.isfinite(moved) and rho == rho):
        return float("nan")
    if moved == 0.0:
        return 0.0
    return INF if rho == 0.0 else moved / rho


def _ldd_tokens_py(h_ref, h_cand, unembed, top_k):
    out, degenerate, size = [], 0, len(unembed)
    for hr, hc in zip(h_ref, h_cand):
        z = [math.fsum(map(operator.mul, u, hr)) for u in unembed]
        a = max(range(size), key=z.__getitem__)
        rivals = range(size) if top_k is None else heapq.nlargest(top_k + 1, range(size), key=z.__getitem__)
        rho = INF if all(map(math.isfinite, z)) else float("nan")
        for j in rivals:
            if j == a:
                continue
            width = _dist(unembed[a], unembed[j])
            if width == 0.0:      # the same output row twice: no boundary between the two
                degenerate += 1
            elif (z[a] - z[j]) / width < rho:
                rho = (z[a] - z[j]) / width
        out.append((_ldd_value(_dist(hc, hr), rho), rho, a))
    return out, degenerate


def _np_matrix(rows):
    return rows.numpy() if isinstance(rows, Matrix) else _np.asarray(rows, dtype=_np.float64)


def _ldd_tokens_np(h_ref, h_cand, unembed, top_k):
    np = _np
    f64 = np.float64
    hr_all, hc_all, u = _np_matrix(h_ref), _np_matrix(h_cand), _np_matrix(unembed)
    size, dim = u.shape
    block = max(1, (1 << 23) // max(1, dim))             # rows of U per float64 block (64 MB)
    chunk = max(1, (1 << 22) // max(1, size))            # positions per pass over U

    def times(right):                                    # U @ right, in float64, block by block
        res = np.empty((size, right.shape[1]), dtype=f64)
        for s in range(0, size, block):
            res[s:s + block] = np.asarray(u[s:s + block], dtype=f64) @ right
        return res

    norm2 = np.empty(size, dtype=f64)
    for s in range(0, size, block):
        part = np.asarray(u[s:s + block], dtype=f64)
        norm2[s:s + block] = np.einsum("ij,ij->i", part, part)
    out, degenerate = [], 0
    with np.errstate(all="ignore"):
        for t0 in range(0, len(hr_all), chunk):
            hr = np.asarray(hr_all[t0:t0 + chunk], dtype=f64)
            hc = np.asarray(hc_all[t0:t0 + chunk], dtype=f64)
            cols = np.arange(len(hr))
            z = times(hr.T)
            a = z.argmax(axis=0)
            finite = np.isfinite(z).all(axis=0)
            gap = z[a, cols][None, :] - z
            ua = np.asarray(u[a], dtype=f64)
            moved = np.sqrt(np.einsum("ij,ij->i", hc - hr, hc - hr))
            if top_k is None:
                na2 = np.einsum("ij,ij->i", ua, ua)
                scale = norm2[:, None] + na2[None, :]
                d2 = scale - 2.0 * times(ua.T)
            for t in range(len(hr)):
                if top_k is None:
                    # The expanded form loses digits for two nearly equal rows: redo those directly.
                    near = np.nonzero(~(d2[:, t] > 1e-6 * scale[:, t]))[0]
                    width2, gaps = d2[:, t], gap[:, t]
                    if near.size:
                        diff = np.asarray(u[near], dtype=f64) - ua[t]
                        width2[near] = np.einsum("ij,ij->i", diff, diff)
                    keep = np.ones(size, dtype=bool)
                    keep[a[t]] = False
                else:
                    rivals = np.argsort(-z[:, t], kind="stable")[:top_k + 1]
                    diff = np.asarray(u[rivals], dtype=f64) - ua[t]
                    width2, gaps, keep = np.einsum("ij,ij->i", diff, diff), gap[rivals, t], rivals != a[t]
                live = keep & (width2 > 0.0)
                degenerate += int(keep.sum() - live.sum())
                rho = float((gaps[live] / np.sqrt(width2[live])).min()) if live.any() else INF
                if not finite[t]:
                    rho = float("nan")
                out.append((_ldd_value(float(moved[t]), rho), rho, int(a[t])))
    return out, degenerate


def _ldd_tokens(h_ref, h_cand, unembed, top_k, use_numpy):
    n_ref, n_cand, size = len(h_ref), len(h_cand), len(unembed)
    if n_ref != n_cand:
        raise ValueError("the hidden-state dumps hold %d and %d positions" % (n_ref, n_cand))
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if top_k is not None and top_k >= size - 1:
        top_k = None      # every rival is inside the subset: this is the exact radius
    if not n_ref:
        return [], 0, top_k
    if _want_numpy(use_numpy):
        tokens, degenerate = _ldd_tokens_np(h_ref, h_cand, unembed, top_k)
    else:
        rows = [list(m.rows()) if isinstance(m, Matrix) else m for m in (h_ref, h_cand, unembed)]
        dims = {len(r) for m in rows for r in m}
        if len(dims) != 1:
            raise ValueError("the hidden states and the output matrix do not share one width: %s" % sorted(dims))
        tokens, degenerate = _ldd_tokens_py(rows[0], rows[1], rows[2], top_k)
    return tokens, degenerate, top_k


def ldd_per_token(h_ref, h_cand, unembed, top_k=None, use_numpy=None):
    """(LDD, rho, reference top token) for every position. See ldd_metrics."""
    return _ldd_tokens(h_ref, h_cand, unembed, top_k, use_numpy)[0]


def ldd_metrics(h_ref, h_cand, unembed, top_k=None, use_numpy=None):
    """Logit Distance Delta of every position, summarized.

    h_ref and h_cand are [T, D] hidden states after the final norm, unembed is
    the [V, D] reference output matrix (no bias), each a sequence of rows or a
    Matrix. rho is taken over every other token (exact), or with top_k over the
    top_k tokens with the highest reference logits only. The subset can only make
    rho larger, so its LDD is a lower bound and proves nothing: the result then
    says guarantee False."""
    tokens, degenerate, used_k = _ldd_tokens(h_ref, h_cand, unembed, top_k, use_numpy)
    good = [t[0] for t in tokens if t[0] == t[0]]
    out = {"n_tokens": len(good), "invalid_rows": len(tokens) - len(good), "vocab": len(unembed),
           "rho_mode": "exact" if used_k is None else "top_k", "top_k": used_k, "guarantee": used_k is None,
           "degenerate_pairs": degenerate}
    if good:
        below = sum(1 for v in good if v < 1.0)
        out.update(_spread(good), frac_lt_1=below / len(good), frac_ge_1=1.0 - below / len(good))
    return out


# ---------------------------------------------------------------- files

_FLOATS = {"f2": ("e", 2), "f4": ("f", 4), "f8": ("d", 8)}


class Matrix:
    """A [rows, cols] block of floats inside a file, read one row at a time."""

    def __init__(self, path, offset, n_rows, n_cols, dtype="<f4"):
        order = dtype[0] if dtype[0] in "<>" else ("<" if sys.byteorder == "little" else ">")
        if dtype[-2:] not in _FLOATS or dtype[:-2] not in ("<", ">", "=", "|", ""):
            raise ValueError("%s: unsupported number type %r (float16, float32 and float64 are read)" % (path, dtype))
        self.path, self.offset, self.n_rows, self.n_cols = str(path), offset, n_rows, n_cols
        self.dtype = order + dtype[-2:]
        self._code, self._size = _FLOATS[dtype[-2:]]
        self._swap = (order == "<") != (sys.byteorder == "little")
        if Path(path).stat().st_size < offset + n_rows * n_cols * self._size:
            raise ValueError("%s is shorter than its %d x %d rows" % (path, n_rows, n_cols))

    def __len__(self):
        return self.n_rows

    def rows(self):
        width = self.n_cols * self._size
        with open(self.path, "rb") as fh:
            fh.seek(self.offset)
            for _ in range(self.n_rows):
                data = fh.read(width)
                if len(data) != width:
                    raise ValueError("%s ended inside a row" % self.path)
                if self._size == 2:
                    yield array("d", struct.unpack("%s%de" % (self.dtype[0], self.n_cols), data))
                    continue
                row = array(self._code)
                row.frombytes(data)
                if self._swap:
                    row.byteswap()
                yield row

    def numpy(self):
        return _np.memmap(self.path, dtype=self.dtype, mode="r", offset=self.offset, shape=(self.n_rows, self.n_cols))


def _npy_matrix(path):
    with open(path, "rb") as fh:
        head = fh.read(10)
        if head[:6] != b"\x93NUMPY" or len(head) < 10:
            raise ValueError("%s is not a .npy file" % path)
        if head[6] == 1:
            size, start = struct.unpack("<H", head[8:10])[0], 10
        else:
            size, start = struct.unpack("<I", head[8:10] + fh.read(2))[0], 12
        try:
            info = ast.literal_eval(fh.read(size).decode("latin-1"))
            shape, dtype = tuple(int(x) for x in info["shape"]), str(info["descr"])
        except (ValueError, SyntaxError, KeyError, TypeError):
            raise ValueError("%s: unreadable .npy header" % path) from None
    if len(shape) == 1:
        shape = (1,) + shape
    if len(shape) != 2 or (info.get("fortran_order") and min(shape) > 1):
        raise ValueError("%s: expected a C-ordered [rows, cols] array, got shape %s" % (path, info.get("shape")))
    return Matrix(path, start + size, shape[0], shape[1], dtype)


def _is_npy(path):
    with open(path, "rb") as fh:
        return fh.read(6) == b"\x93NUMPY"


def load_matrix(path, cols=None):
    """A [rows, cols] float matrix: a .npy file, or raw little-endian float32 with a known width."""
    if _is_npy(path):
        return _npy_matrix(path)
    size = Path(path).stat().st_size
    if not cols or cols < 1:
        raise ValueError("%s is raw float32: its row width must be given" % path)
    if not size or size % (4 * cols):
        raise ValueError("%s: %d bytes is not a whole number of float32 rows of width %d" % (path, size, cols))
    return Matrix(path, 0, size // (4 * cols), cols, "<f4")


def dump_ref_rows(n_tokens, tail=0, stride=1):
    """The positions a --dump-ref file holds logits for. Row r predicts token r + 1.
    The plain file holds every position. With INK_KLD_TAIL the file holds every
    stride-th of the last `tail` positions that have a next token."""
    return list(_dump_ref_range(n_tokens, tail, stride))


def _dump_ref_range(n_tokens, tail, stride):
    if tail < 1:
        return range(n_tokens)
    last = n_tokens - 2
    return range(max(0, last - tail + 1), last + 1, max(1, stride))


def _dump_ref_header(path):
    """(tokens, vocab, tail, stride, positions, offset of the logits) of a
    --dump-ref file, or None when the header and the file size do not agree."""
    size = Path(path).stat().st_size
    with open(path, "rb") as fh:
        head = fh.read(16)
        if len(head) < 16:
            return None
        n, vocab, tail, stride = struct.unpack("<4i", head)
        if n > 1:
            tail, stride, start = 0, 1, 8
        elif n < -1 and tail >= 1 and stride >= 1:
            n, start = -n, 16
        else:
            return None
        # A range, not a list: a raw file read as a header can name billions of tokens.
        positions = _dump_ref_range(n, tail, stride)
        if vocab < 1 or size != start + 4 * n + 4 * len(positions) * vocab:
            return None
        fh.seek(start)
        tokens = array("i")
        tokens.frombytes(fh.read(4 * n))
        if sys.byteorder != "little":
            tokens.byteswap()
    return list(tokens), vocab, tail, stride, list(positions), start + 4 * n


def write_dump_ref(path, tokens, rows, tail=0, stride=1):
    """Write logits in the layout of the engine's --dump-ref:
    int32 n_tokens, int32 vocab, int32 tokens[n_tokens], float32 logits[rows * vocab],
    or with a row selection int32 -n_tokens, int32 vocab, int32 tail, int32 stride, then the same.
    All little-endian. The file can be given back to --kld-eval."""
    tokens, rows = list(tokens), [array("f", row) for row in rows]
    vocab = len(rows[0]) if rows else 0
    if len(tokens) < 2 or len(rows) != len(_dump_ref_range(len(tokens), tail, stride)) or any(len(r) != vocab for r in rows):
        raise ValueError("--dump-ref needs at least 2 tokens and one row of equal width for every position it holds")
    head = struct.pack("<4i", -len(tokens), vocab, tail, stride) if tail >= 1 else struct.pack("<2i", len(tokens), vocab)
    ids = array("i", tokens)
    if sys.byteorder != "little":
        ids.byteswap()
        for row in rows:
            row.byteswap()
    with open(path, "wb") as fh:
        fh.write(head + ids.tobytes())
        for row in rows:
            fh.write(row.tobytes())


class TopKRows:
    """The rows of a q4lite teacher-forced file (--jobs ... --out DIR writes DIR/<id>.tf.bin):
    int32 rows, int32 K, int32 ids[rows, K], float32 logits[rows, K], float32 logsumexp[rows],
    little-endian, each row sorted from the highest logit down. It holds whole rows only when
    the run asked for the whole vocabulary (--top at least the vocabulary size); then the ids
    of a row are every token once, and the row is put back in token order."""

    def __init__(self, path):
        self.path = str(path)
        size = Path(path).stat().st_size
        with open(path, "rb") as fh:
            head = fh.read(8)
        self.n_rows, self.n_cols = struct.unpack("<2i", head) if len(head) == 8 else (0, 0)
        if self.n_rows < 1 or self.n_cols < 1 or size != 8 + 4 * self.n_rows * (2 * self.n_cols + 1):
            raise ValueError("%s: the .tf.bin header does not match the file size" % path)

    @classmethod
    def matches(cls, path):
        try:
            return bool(cls(path))
        except ValueError:
            return False

    def __len__(self):
        return self.n_rows

    def rows(self):
        width = 4 * self.n_cols
        with open(self.path, "rb") as ids_fh, open(self.path, "rb") as logit_fh:
            ids_fh.seek(8)
            logit_fh.seek(8 + width * self.n_rows)
            for index in range(self.n_rows):
                ids, values = array("i"), array("f")
                ids.frombytes(ids_fh.read(width))
                values.frombytes(logit_fh.read(width))
                if sys.byteorder != "little":
                    ids.byteswap()
                    values.byteswap()
                if len(set(ids)) != self.n_cols or min(ids) != 0 or max(ids) != self.n_cols - 1:
                    raise ValueError("%s row %d holds only the top %d logits, not the whole vocabulary: "
                                     "write it again with --top set to the vocabulary size"
                                     % (self.path, index, self.n_cols))
                row = array("f", bytes(width))
                for token, value in zip(ids, values):
                    row[token] = value
                yield row


class LogitDump:
    """The logits of one build: rows() yields (row of logits, real next token or None)."""

    def __init__(self, path, fmt, matrix=None, tokens=None, positions=None, meta=None):
        self.path, self.format, self.matrix = str(path), fmt, matrix
        self.tokens, self.positions, self.meta = tokens, positions, dict(meta or {})
        self.targets = None     # set by the caller: one next token per row, replaces the file's own

    def _own_targets(self):
        if self.tokens is None:
            return None
        return [self.tokens[p + 1] if p + 1 < len(self.tokens) else None for p in self.positions]

    def rows(self):
        if self.matrix is None:
            pairs = _jsonl_rows(self.path)
        else:
            own = self._own_targets()
            pairs = zip(self.matrix.rows(), own if own is not None else repeat(None))
        if self.targets is None:
            yield from pairs
            return
        given = iter(self.targets)
        for row, _ in pairs:
            target = next(given, _MISSING)
            if target is _MISSING:
                raise ValueError("%s: fewer target tokens than rows" % self.path)
            yield row, target
        if next(given, _MISSING) is not _MISSING:
            raise ValueError("%s: more target tokens than rows" % self.path)

    def public(self):
        out = {"path": self.path, "format": self.format, "bytes": Path(self.path).stat().st_size}
        if self.matrix is not None:
            out.update(rows=self.matrix.n_rows, vocab=self.matrix.n_cols)
        out.update(self.meta)
        return out


def _jsonl_rows(path):
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                logits = item["logits"] if isinstance(item, dict) else item
                target = item.get("target") if isinstance(item, dict) else None
                yield array("d", logits), None if target is None else operator.index(target)
            except (ValueError, KeyError, TypeError):
                raise ValueError("%s line %d: expected a list of logits or {\"logits\": [...], \"target\": id}"
                                 % (path, number)) from None


def load_logits(path, fmt="auto", vocab=None):
    """Open a logit dump. Formats:

      dump-ref  the engine's --dump-ref file (see write_dump_ref); it carries the tokens
      tf        the q4lite teacher-forced file <id>.tf.bin, written with --top >= vocabulary (see TopKRows)
      raw       float32 rows with no header, as --dump-logits and kld_logits.bin; needs vocab
      npy       a [T, V] array of float16, float32 or float64
      jsonl     one position per line: a list of logits, or {"logits": [...], "target": id}

    auto picks npy and jsonl by content and name, then dump-ref or tf when the
    header matches the file size exactly, then raw."""
    path = str(path)
    if not Path(path).is_file():
        raise ValueError("%s: no such file" % path)
    if fmt == "auto":
        if _is_npy(path):
            fmt = "npy"
        elif path.lower().endswith((".jsonl", ".ndjson")):
            fmt = "jsonl"
        else:
            fmt = "dump-ref" if _dump_ref_header(path) else "tf" if TopKRows.matches(path) else "raw"
    if fmt == "npy":
        return LogitDump(path, fmt, _npy_matrix(path))
    if fmt == "jsonl":
        return LogitDump(path, fmt)
    if fmt == "tf":
        rows = TopKRows(path)
        if vocab and vocab != rows.n_cols:
            raise ValueError("%s holds %d logits per row, not %d" % (path, rows.n_cols, vocab))
        return LogitDump(path, fmt, rows)
    if fmt == "raw":
        if not vocab:
            raise ValueError("%s is not a --dump-ref file; for raw float32 rows give the vocabulary size" % path)
        return LogitDump(path, fmt, load_matrix(path, vocab))
    if fmt != "dump-ref":
        raise ValueError("unknown format %r" % fmt)
    head = _dump_ref_header(path)
    if head is None:
        raise ValueError("%s: the --dump-ref header does not match the file size" % path)
    tokens, size, tail, stride, positions, start = head
    if vocab and vocab != size:
        raise ValueError("%s holds a vocabulary of %d, not %d" % (path, size, vocab))
    meta = {"n_tokens": len(tokens), "row_selection": {"tail": tail, "stride": stride} if tail else None}
    return LogitDump(path, fmt, Matrix(path, start, len(positions), size, "<f4"), tokens, positions, meta)


def compare_dumps(ref, cand, use_numpy=None, targets_only=False):
    """compare_logits for two LogitDump objects, after checking that they read the same tokens."""
    if ref.tokens is not None and cand.tokens is not None and (ref.tokens, ref.positions) != (cand.tokens, cand.positions):
        raise ValueError("the two dumps were made from different tokens or keep different positions")

    def triples():
        for index, (one, two) in enumerate(zip_longest(ref.rows(), cand.rows(), fillvalue=_MISSING)):
            if one is _MISSING or two is _MISSING:
                raise ValueError("the reference and the candidate hold a different number of rows")
            if None not in (one[1], two[1]) and one[1] != two[1]:
                raise ValueError("row %d: the two dumps name different next tokens" % index)
            yield one[0], two[0], one[1] if one[1] is not None else two[1]
    return _compare(triples(), use_numpy, targets_only)


def read_targets(path):
    """One next token per row: a JSON list, or numbers separated by spaces, commas or lines. null is no target."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        items = json.loads(text)
    except ValueError:
        items = [None if x.lower() in ("null", "none") else x for x in text.replace(",", " ").split()]
    try:
        return [None if x is None else operator.index(x) if not isinstance(x, str) else int(x)
                for x in (items if isinstance(items, list) else [items])]
    except (ValueError, TypeError):
        raise ValueError("%s: expected a list of token ids" % path) from None


# ---------------------------------------------------------------- gates and report

GATES = (("tv_mean", "TV mean", ("logits", "tv", "mean")),
         ("cvar_1", "CVaR 1%", ("logits", "cvar", "cvar_1")),
         ("cvar_10", "CVaR 10%", ("logits", "cvar", "cvar_10")),
         ("confident_flips", "confident flips (>= 1 nat)", ("logits", "confident_flips_1nat", "count")),
         ("kld_mean", "KLD mean", ("logits", "kld", "mean")),
         ("ldd", "LDD max", ("ldd", "max")))


def evaluate_gates(report, limits):
    """Compare the report with the limits ({gate name: largest allowed value}).
    A value above its limit fails. A row that could not be scored always fails.
    Raises ValueError for a limit on something that was not measured."""
    gates = []
    for key, label, where in GATES:
        if limits.get(key) is None:
            continue
        value = report
        for step in where:
            value = value.get(step) if isinstance(value, dict) else None
        if value is None and (report.get(where[0]) or {}).get("invalid_rows"):
            continue      # nothing could be scored: the invalid_rows gate below fails the run
        if value is None:
            raise ValueError("a limit on %s was given, but it was not measured" % label)
        gates.append({"name": key, "label": label, "value": value, "limit": limits[key],
                      "passed": bool(value <= limits[key])})
    invalid = sum((report.get(part) or {}).get("invalid_rows", 0) for part in ("logits", "ldd"))
    if invalid:
        gates.append({"name": "invalid_rows", "label": "rows with a NaN or an infinity", "value": invalid, "limit": 0,
                      "passed": False})
    return gates


def build_report(logits=None, ldd=None, limits=None, inputs=None, label="", use_numpy=None):
    report = {"schema": SCHEMA, "label": label, "inputs": inputs or {}, "logits": logits, "ldd": ldd,
              "backend": "numpy %s" % _np.__version__ if _want_numpy(use_numpy) else "python",
              "python": platform.python_version(), "notes": []}
    if logits and logits.get("cvar") and logits["n_tokens"] < 100:
        report["notes"].append("only %d positions were scored: CVaR 1%% is the single worst position"
                               % logits["n_tokens"])
    if ldd and not ldd["guarantee"]:
        report["notes"].append("LDD used the top %d rivals only: it is a lower bound, and LDD < 1 proves nothing"
                               % ldd["top_k"])
    if ldd and ldd["degenerate_pairs"]:
        report["notes"].append("%d rival rows equal the winner's output row and were skipped" % ldd["degenerate_pairs"])
    report["gates"] = evaluate_gates(report, limits or {})
    report["passed"] = all(g["passed"] for g in report["gates"])
    return report


def _clean(value):
    """Infinity and NaN are not JSON: write them as text."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if value != value else "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return [_clean(v) for v in value] if isinstance(value, (list, tuple)) else value


def to_json(report):
    return json.dumps(_clean(report), indent=1, sort_keys=True, allow_nan=False) + "\n"


def _num(value):
    if value is None:
        return "n/a"
    return "%d" % value if isinstance(value, int) else "%.6g" % value


def _pct(value):
    return "%.3f%%" % (100.0 * value)


def _table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(" --- " for _ in head) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in rows])


def _metric_rows(report):
    """(metric, value, detail) lines shared by the text and the Markdown output."""
    out, lg, ldd = [], report.get("logits"), report.get("ldd")
    if lg and lg.get("tv"):
        tv, cv, kld = lg["tv"], lg["cvar"], lg["kld"]
        one, p90 = lg["confident_flips_1nat"], lg["confident_flips_p90"]
        out += [
            ("Positions scored", _num(lg["n_tokens"]), "vocabulary %d, %d rows not scored" % (lg["vocab"], lg["invalid_rows"])),
            ("TV mean", _num(tv["mean"]), "p50 %s, p95 %s, p99 %s, max %s" % tuple(_num(tv[k]) for k in ("p50", "p95", "p99", "max"))),
            ("CVaR 10%", _num(cv["cvar_10"]), "mean TV of the worst %d of %d positions" % (cv["cvar_10_tokens"], lg["n_tokens"])),
            ("CVaR 1%", _num(cv["cvar_1"]), "mean TV of the worst %d of %d positions" % (cv["cvar_1_tokens"], lg["n_tokens"])),
            ("Top-1 agreement", _pct(lg["top1"]["agreement"]), "%d flips" % lg["top1"]["flips"]),
            ("Confident flips, margin >= 1 nat", _num(one["count"]),
             "%s of all positions; the reference was this sure at %d" % (_pct(one["rate"]), one["confident_tokens"])),
            ("Confident flips, p >= 0.90", _num(p90["count"]),
             "%s of all positions; the reference was this sure at %d" % (_pct(p90["rate"]), p90["confident_tokens"])),
            ("KLD mean", _num(kld["mean"]), "p99 %s, max %s" % (_num(kld["p99"]), _num(kld["max"]))),
            ("Largest logit difference", _num(lg["max_abs_logit_diff"]["max"]),
             "mean of the per-position largest %s" % _num(lg["max_abs_logit_diff"]["mean"]))]
        if lg["cosine_similarity"]:
            out.append(("Cosine similarity mean", _num(lg["cosine_similarity"]["mean"]),
                        "min %s" % _num(lg["cosine_similarity"]["min"])))
        if lg["dnll"]:
            out.append(("dNLL mean", "%+.6g" % lg["dnll"]["mean"], "%d targets, PPL %s reference and %s candidate" % (
                lg["dnll"]["n"], _num(lg["dnll"]["ppl_ref"]), _num(lg["dnll"]["ppl_cand"]))))
        else:
            out.append(("dNLL mean", "n/a", "the dumps carry no next tokens"))
    elif lg:
        out.append(("Positions scored", "0", "%d rows not scored" % lg["invalid_rows"]))
    if ldd and "mean" in ldd:
        mode = "every rival (exact)" if ldd["guarantee"] else "top %d rivals (lower bound)" % ldd["top_k"]
        out += [("LDD mean", _num(ldd["mean"]), "p95 %s, p99 %s, max %s; %d positions, %s" % (
                    _num(ldd["p95"]), _num(ldd["p99"]), _num(ldd["max"]), ldd["n_tokens"], mode)),
                ("LDD < 1", _pct(ldd["frac_lt_1"]), "LDD >= 1 at %s" % _pct(ldd["frac_ge_1"]))]
    return out


def render_text(report):
    lines = ["%-34s %-14s %s" % row for row in _metric_rows(report)]
    lines += ["gate %-29s %-14s limit %s: %s" % (g["label"], _num(g["value"]), _num(g["limit"]),
                                                 "pass" if g["passed"] else "FAIL") for g in report["gates"]]
    lines += ["note: " + note for note in report["notes"]]
    lines.append("result: %s" % ("pass" if report["passed"] else "FAIL") if report["gates"] else "result: no gate was set")
    return "\n".join(lines) + "\n"


def render_markdown(report):
    """The report as Markdown. Plain ASCII punctuation only."""
    out = ["# Tundra quality report", "", report.get("label") or "No label given.", ""]
    names = [(k, v) for k, v in sorted(report["inputs"].items()) if v]
    if names:
        out += [_table(["Input", "File", "Format", "Rows"], [
            [k, v["path"], v["format"], v.get("rows", "n/a")] for k, v in names]), ""]
    out += [_table(["Metric", "Value", "Detail"], _metric_rows(report)), ""]
    out += ["Computed with %s, Python %s." % (report["backend"], report["python"]), ""]
    out += ["## Gates", ""]
    if report["gates"]:
        out += [_table(["Gate", "Value", "Limit", "Result"], [
            [g["label"], _num(g["value"]), _num(g["limit"]), "pass" if g["passed"] else "FAIL"]
            for g in report["gates"]]), "", "Result: %s." % ("pass" if report["passed"] else "FAIL"), ""]
    else:
        out += ["No gate was set.", ""]
    out += ["## Notes", ""] + (["- " + note for note in report["notes"]] or ["None."]) + [""]
    return "\n".join(out)


# ---------------------------------------------------------------- command line

def parse_args(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", metavar="FILE", help="logit dump of the reference build")
    ap.add_argument("--cand", metavar="FILE", help="logit dump of the build under test, made from the same tokens")
    ap.add_argument("--format", choices=("auto", "dump-ref", "tf", "raw", "npy", "jsonl"), default="auto",
                    help="format of both dumps (default: detect each one)")
    ap.add_argument("--vocab", type=int, metavar="V", help="vocabulary size, needed for raw float32 dumps")
    ap.add_argument("--targets", metavar="FILE", help="file with the real next token of every row, for dumps that carry none")
    ap.add_argument("--targets-only", action="store_true",
                    help="score only the rows that have a next token, as the engine's --kld-eval does")
    ap.add_argument("--h-ref", metavar="FILE", help="LDD: [T, D] final hidden states of the reference (.npy or raw float32)")
    ap.add_argument("--h-cand", metavar="FILE", help="LDD: [T, D] final hidden states of the build under test")
    ap.add_argument("--unembed", metavar="FILE", help="LDD: [V, D] output embedding matrix of the reference")
    ap.add_argument("--hidden-dim", type=int, metavar="D", help="LDD: D, needed for raw float32 files")
    ap.add_argument("--ldd-top-k", type=int, metavar="K", help="LDD: look at the K highest rivals only (a lower bound)")
    ap.add_argument("--json", metavar="OUT.JSON", help="write the full report as JSON")
    ap.add_argument("--markdown", action="store_true", help="print the report as Markdown")
    ap.add_argument("--label", default="", help="one line for the head of the report")
    ap.add_argument("--no-numpy", action="store_true", help="use the plain Python path even when numpy is installed")
    ap.add_argument("--max-tv-mean", type=float, metavar="X", help="fail when the mean TV is above X")
    ap.add_argument("--max-cvar1", type=float, metavar="X", help="fail when CVaR 1%% of the TV is above X")
    ap.add_argument("--max-cvar10", type=float, metavar="X", help="fail when CVaR 10%% of the TV is above X")
    ap.add_argument("--max-confident-flips", type=int, metavar="N",
                    help="fail when more than N positions flip where the reference margin was at least 1 nat")
    ap.add_argument("--max-kld-mean", type=float, metavar="X", help="fail when the mean KLD is above X")
    ap.add_argument("--max-ldd", type=float, metavar="X", help="fail when the largest LDD is above X")
    opts = ap.parse_args(argv)
    ldd = [opts.h_ref, opts.h_cand, opts.unembed]
    if bool(opts.ref) != bool(opts.cand) or (any(ldd) and not all(ldd)) or not (opts.ref or all(ldd)):
        ap.error("give --ref and --cand, or --h-ref, --h-cand and --unembed, or both sets")
    return opts


def main(argv=None, prog=None):
    """Exit code 0: every gate passed (or none was set). 1: a gate failed. 2: the input could not be used."""
    opts = parse_args(argv, prog)
    use_numpy = False if opts.no_numpy else None
    limits = {"tv_mean": opts.max_tv_mean, "cvar_1": opts.max_cvar1, "cvar_10": opts.max_cvar10,
              "confident_flips": opts.max_confident_flips, "kld_mean": opts.max_kld_mean, "ldd": opts.max_ldd}
    try:
        logits = ldd = None
        inputs = {}
        if opts.ref:
            ref, cand = (load_logits(p, opts.format, opts.vocab) for p in (opts.ref, opts.cand))
            if opts.targets:
                ref.targets = read_targets(opts.targets)
            logits = compare_dumps(ref, cand, use_numpy, opts.targets_only)
            if not logits["n_tokens"] and not logits["invalid_rows"]:
                raise ValueError("no position was scored")
            inputs.update(ref=ref.public(), cand=cand.public())
        if opts.unembed:
            files = [load_matrix(p, opts.hidden_dim) for p in (opts.h_ref, opts.h_cand, opts.unembed)]
            if len({m.n_cols for m in files}) != 1:
                raise ValueError("the hidden states and the output matrix do not share one width")
            ldd = ldd_metrics(files[0], files[1], files[2], opts.ldd_top_k, use_numpy)
            for name, m in zip(("h_ref", "h_cand", "unembed"), files):
                inputs[name] = {"path": m.path, "format": "npy" if _is_npy(m.path) else "raw", "rows": m.n_rows,
                                "cols": m.n_cols}
        report = build_report(logits, ldd, limits, inputs, opts.label, use_numpy)
        if opts.json:
            Path(opts.json).write_text(to_json(report), encoding="utf-8")
    except (ValueError, OSError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    sys.stdout.write(render_markdown(report) if opts.markdown else render_text(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
