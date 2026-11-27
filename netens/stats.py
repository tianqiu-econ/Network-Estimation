"""Reporting ensemble results with uncertainty.

A share computed on N random networks is an estimate: report it with a confidence interval
(Wilson for proportions), compare two criteria on the same networks with a paired test
(McNemar), and use the bootstrap for anything else (means of losses, medians).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def share(flags, z=1.96):
    """dict(share, lo, hi, n) for an iterable of booleans (None entries are dropped)."""
    f = [bool(x) for x in flags if x is not None]; k, n = sum(f), len(f)
    lo, hi = wilson(k, n, z)
    return dict(share=(k / n if n else None), lo=lo, hi=hi, n=n)


def bootstrap_ci(values, stat=np.mean, B=2000, seed=0, level=.95):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return dict(stat=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    bs = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(B)])
    a = (1 - level) / 2
    return dict(stat=float(stat(v)), lo=float(np.quantile(bs, a)), hi=float(np.quantile(bs, 1 - a)), n=len(v))


def mcnemar(a, b):
    """Exact McNemar test for paired booleans (e.g. 'criterion disagrees' under two treatments on the
    same networks). Returns dict(n10, n01, p_value)."""
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n10 = int(np.sum(a & ~b)); n01 = int(np.sum(~a & b))
    p = binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0
    return dict(n10=n10, n01=n01, p_value=float(p))


def by_group(rows, key, summarize):
    """Apply ``summarize(list_of_rows)`` within each value of row[key]."""
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return {g: summarize(v) for g, v in groups.items()}
