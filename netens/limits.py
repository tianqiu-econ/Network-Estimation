"""The two limits of Katz-type objects, and how to check statements about them.

**Weak spillovers (lam -> 0).** (I - lam A)^{-1} = sum_k lam^k A^k counts walks, so
    [(I - lam A)^{-1} a]_i [(I - lam A)^{-1} b]_i = lam^d nu_i + O(lam^{d+1}),
where d is the distance between supp(a) and supp(b) and nu_i > 0 exactly for nodes on shortest
a-b paths (nu_i = weighted products of shortest-path counts). Targeting results "as spillovers
vanish" become shortest-path combinatorics.

**Strong spillovers (lam rho -> 1).** The Perron term dominates: (1 - lam rho) (I - lam A)^{-1} w
-> (v'w) v, so every Katz ranking converges to the eigenvector ranking, with error O(1 - lam rho).

For both, the check is the same: compute the exact object on a sequence approaching the limit and
verify that the relative error falls at the predicted rate (log-log slope ~ 1). In a bipartite
graph all walks between two nodes have the same parity, the lam^{d+1} term vanishes and the weak-limit
slope is ~ 2: a slope of at least 1 is the claim.
"""
from __future__ import annotations

import numpy as np

from .centrality import bfs_counts, eigenvector, katz, katz_matrix, spectral_radius


def loglog_slope(x, y):
    """Least-squares slope of log y on log x (estimated order of convergence)."""
    x = np.asarray(x, float); y = np.asarray(y, float); ok = (x > 0) & (y > 0)
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


def geodesic_weight(A, a, b):
    """Leading coefficient nu and order d of (S a)_i (S b)_i as lam -> 0."""
    n = len(A); Sa = np.nonzero(a)[0]; Sb = np.nonzero(b)[0]
    D, Sg = {}, {}
    for s in set(Sa) | set(Sb):
        D[s], Sg[s] = bfs_counts(A, s)
    d = min(D[j][l] for j in Sa for l in Sb)
    nu = np.zeros(n)
    for i in range(n):
        for j in Sa:
            for l in Sb:
                if D[j][l] == d and D[j][i] + D[l][i] == d:
                    nu[i] += a[j] * b[l] * Sg[j][i] * Sg[l][i]
    return nu, int(d)


def weak_limit_check(A, a, b, fracs=(.1, .03, .01, .003)):
    """Relative error of the lam^d nu expansion along lam rho = fracs; returns dict with the slope."""
    nu, d = geodesic_weight(A, a, b); rho = spectral_radius(A); errs = []
    for f in fracs:
        S = katz_matrix(A, f / rho); prod = (S @ a) * (S @ b)
        errs.append(float(np.max(np.abs(prod / (f / rho) ** d - nu)) / nu.max()))
    return dict(d=d, nu=nu, fracs=list(fracs), rel_err=errs, slope=loglog_slope(fracs, errs))


def strong_limit_check(A, w=None, gaps=(.1, .03, .01, .003)):
    """Distance between normalized Katz centrality and the Perron vector along 1 - lam rho = gaps."""
    n = len(A); w = np.ones(n) if w is None else np.asarray(w, float)
    v = eigenvector(A); rho = spectral_radius(A); errs = []
    for g in gaps:
        k = katz(A, (1 - g) / rho, w); k = k / k.sum()
        errs.append(float(np.max(np.abs(k - v)) / v.max()))
    return dict(gaps=list(gaps), rel_err=errs, slope=loglog_slope(gaps, errs), perron=v)
