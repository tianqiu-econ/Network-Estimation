"""Checks run over an ensemble.

* ``MaxErr``            -- worst relative error of "closed form = brute force" identities;
* ``check_theorem``     -- prediction vs truth on every instance, mismatches classified as ties;
* ``certified_argmax``  -- when only an approximation of an index is available, a rigorous
                           certificate that its argmax is the true argmax (gap > 2 x error bound);
* ``disagreement``      -- pairwise disagreement rates between targeting criteria;
* ``value_share``       -- how much of the best achievable value a criterion's choice attains.
"""
from __future__ import annotations

import itertools
import json

import numpy as np


# ----------------------------------------------------------------------------- identities
def rel_err(a, b, floor=1.0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(floor, np.maximum(np.abs(a), np.abs(b)))))


class MaxErr:
    """Track the worst relative error of named identities over many instances."""

    def __init__(self, floor=1.0):
        self.floor, self.err, self.count, self.worst = floor, {}, {}, {}

    def update(self, key, lhs, rhs, case=None):
        e = rel_err(lhs, rhs, self.floor); self.count[key] = self.count.get(key, 0) + 1
        if e >= self.err.get(key, -1.0):
            self.err[key], self.worst[key] = e, case
        return e

    def report(self):
        return {k: dict(max_rel_err=self.err[k], n=self.count[k], worst_case=self.worst[k]) for k in self.err}

    def assert_below(self, tol):
        bad = {k: v for k, v in self.err.items() if v > tol}
        if bad:
            raise AssertionError(f'identities above {tol}: {bad}')
        return True

    def __str__(self):
        return json.dumps(self.report(), indent=1, default=str)


# ----------------------------------------------------------------------------- argmax helpers
def top_two_gap(v):
    """(argmax, relative gap between best and second best)."""
    v = np.asarray(v, float); o = np.argsort(v)[::-1]
    if len(v) < 2:
        return int(o[0]), np.inf
    return int(o[0]), float((v[o[0]] - v[o[1]]) / max(abs(v[o[0]]), 1e-300))


def is_tie(v, rtol=1e-9):
    return top_two_gap(v)[1] < rtol


def argmax_or_outside(v, outside=-1):
    """argmax, or ``outside`` when every value is <= 0 (an outside option such as 'do nothing')."""
    v = np.asarray(v, float)
    return int(np.argmax(v)) if np.max(v) > 0 else outside


def argmax_set(v, rtol=1e-9):
    """All indices within relative tolerance rtol of the maximum (the tied maximizers)."""
    v = np.asarray(v, float); m = v.max()
    return np.nonzero(v >= m - rtol * max(abs(m), 1e-300))[0]


def random_tiebreak(v, f, rtol=1e-9):
    """Expected value of f(j) when a criterion with values v breaks ties uniformly at random.

    Integer-valued indices (degree) and symmetric graphs (regular graphs, where every Katz
    centrality is equal) produce exact ties; picking 'the first' maximizer would bias any
    disagreement rate. Returns the mean of f over the tied maximizers.
    """
    return float(np.mean([f(int(j)) for j in argmax_set(v, rtol)]))


def certified_argmax(approx, err_bound):
    """If |exact - approx| <= err_bound entrywise and the top gap of approx exceeds 2 * err_bound,
    then argmax(exact) = argmax(approx). Returns (index, certified, gap)."""
    approx = np.asarray(approx, float); o = np.argsort(approx)[::-1]
    gap = float(approx[o[0]] - approx[o[1]]) if len(approx) > 1 else np.inf
    return int(o[0]), bool(gap > 2 * err_bound), gap


# ----------------------------------------------------------------------------- theorem checks
def check_theorem(instances, predict, truth, tie=None, keep_rows=True):
    """predict(inst) and truth(inst) return comparable values; tie(inst) -> bool flags exact ties."""
    rows = []
    for x in instances:
        p, v = predict(x), truth(x)
        rows.append(dict(t=x.t, pred=p, truth=v, match=bool(np.all(np.asarray(p) == np.asarray(v))),
                         tie=bool(tie(x)) if tie else False))
    mism = [r for r in rows if not r['match']]; nontie = [r for r in rows if not r['tie']]
    out = dict(N=len(rows), match_share=float(np.mean([r['match'] for r in rows])), n_mismatch=len(mism),
               mismatches_that_are_ties=(float(np.mean([r['tie'] for r in mism])) if mism else None),
               match_share_excluding_ties=(float(np.mean([r['match'] for r in nontie])) if nontie else None))
    if keep_rows:
        out['rows'] = rows
    return out


# ----------------------------------------------------------------------------- comparing criteria
def disagreement(choices):
    """choices: dict criterion -> list of chosen indices (same instances, same order).
    Returns dict 'a vs b' -> dict(rate, n)."""
    out = {}
    for a, b in itertools.combinations(choices, 2):
        x, y = np.asarray(choices[a]), np.asarray(choices[b])
        out[f'{a} vs {b}'] = dict(rate=float(np.mean(x != y)), n=len(x))
    return out


def value_share(values, chosen):
    """values[chosen] / max(values): the share of the attainable value a choice achieves (values >= 0)."""
    values = np.asarray(values, float)
    return float(values[chosen] / values.max()) if values.max() > 0 else 1.0
