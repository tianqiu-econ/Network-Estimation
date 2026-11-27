"""Example 6 -- checking limit results on ensembles.

Weak spillovers (lam rho -> 0): the broker index (S a)_i (S b)_i equals lam^d nu_i + O(lam^{d+1}),
with nu_i > 0 only on shortest a-b paths. Check: error slope ~ 1 in log-log, and the argmax of the
exact index equals the argmax of nu at small lam whenever nu has a unique maximizer.

Strong spillovers (lam rho -> 1): normalized Katz centrality converges to the Perron vector at rate
1 - lam rho. Check: error slope ~ 1, and the Katz target equals the eigenvector target near the limit.
"""
import _path  # noqa: F401
import numpy as np

from netens import centrality as C
from netens import checks as K
from netens import graphs as G
from netens import limits as L
from netens import roles as R
from netens.ensemble import Ensemble
from netens.io import dump_json

roles = lambda r, A, info: dict(zip('ab', [R.weights(len(A), s) for s in R.random(r, len(A), 2, 2)]))
ens = Ensemble('sw12', G.FAMILIES['small_world'], roles=roles, N=200, seed=6000)

weak_slopes, weak_agree, strong_slopes, strong_agree = [], [], [], []
for x in ens:
    a, b = x.roles['a'], x.roles['b']
    wk = L.weak_limit_check(x.A, a, b); weak_slopes.append(wk['slope'])
    if not K.is_tie(wk['nu'], 1e-12):
        S = C.katz_matrix(x.A, 1e-3 / C.spectral_radius(x.A))
        weak_agree.append(int(np.argmax((S @ a) * (S @ b))) == int(np.argmax(wk['nu'])))
    st = L.strong_limit_check(x.A); strong_slopes.append(st['slope'])
    if not K.is_tie(st['perron'], 1e-6):
        strong_agree.append(int(np.argmax(C.katz(x.A, .999 / C.spectral_radius(x.A)))) == int(np.argmax(st['perron'])))

out = dict(weak=dict(slope_quantiles=np.quantile(weak_slopes, [.05, .5, .95]), argmax_agree=float(np.mean(weak_agree)), N=len(weak_agree)),
           strong=dict(slope_quantiles=np.quantile(strong_slopes, [.05, .5, .95]), argmax_agree=float(np.mean(strong_agree)), N=len(strong_agree)))
print(out)
assert out['weak']['argmax_agree'] == 1 and out['strong']['argmax_agree'] == 1
dump_json(out, f'{_path.OUT}/EX06_LIMITS.json')
