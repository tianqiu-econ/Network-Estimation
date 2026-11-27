"""Example 7 -- how a headline rate depends on the ensemble design.

Headline number: the share of networks in which the broker target differs from the naive
B-central target (Example 4), on ER graphs with random placement. One factor at a time around
the baseline: n (expected degree held fixed), expected degree, lam rho, number of source nodes.
Re-run with ``python ex07_sensitivity_grid.py resume`` to compute only missing cells.
"""
import sys

import _path  # noqa: F401
import numpy as np

from netens import centrality as C
from netens import graphs as G
from netens import roles as R
from netens import stats as S
from netens.ensemble import Ensemble
from netens.sensitivity import ofat_grid, run_grid


def cell(n, k, lamrho, ks, N=200, seed=7000):
    def roles(r, A, info):
        ia, ib = R.random(r, len(A), ks, ks)
        return dict(a=R.weights(len(A), ia), b=R.weights(len(A), ib))
    ens = Ensemble('er', lambda r: G.erdos_renyi_mean_degree(r, n, k), roles=roles, N=N, seed=seed)
    flags = []
    for x in ens:
        lam = C.lam_for(x.A, lamrho); a, b = x.roles['a'], x.roles['b']
        flags.append(int(np.argmax(C.product_katz(x.A, lam, a, b))) != int(np.argmax(C.katz(x.A, lam, b))))
    return S.share(flags)


base = dict(n=12, k=3., lamrho=.5, ks=2)
grid = ofat_grid(dict(n=[8, 16, 24], k=[2.5, 4.], lamrho=[.2, .8], ks=[1, 3]))
res = run_grid(cell, base, grid, f'{_path.OUT}/EX07_SENSITIVITY.json', resume='resume' in sys.argv)
