"""Example 5 -- certifying a target computed from an approximation.

Often only an approximation of an index is cheap or available in closed form (a truncated walk
expansion, a first-order formula, an affine fit of a score). If the approximation error is
bounded entrywise by e, and the gap between its two largest entries exceeds 2e, its argmax is
provably the true argmax.

Here the index is Katz centrality and the approximation is the walk expansion truncated at K:
  sum_{k<=K} lam^k A^k w,  with rigorous bound  e = (lam rho)^{K+1} / (1 - lam rho) * ||w||_2
(for symmetric A, ||A^k w||_2 <= rho^k ||w||_2 bounds every entry). We report, by K, the share of
networks whose target is certified, and verify that every certified target is correct.
"""
import _path  # noqa: F401
import numpy as np

from netens import centrality as C
from netens import checks as K
from netens import graphs as G
from netens.ensemble import Ensemble
from netens.io import dump_json

frac = .7
ens = Ensemble('er12', G.FAMILIES['erdos_renyi'], N=300, seed=5000)
out = {}
for Kt in (1, 2, 4, 8, 16, 32):
    cert, correct_if_cert, agree_uncert = [], [], []
    for x in ens:
        rho = C.spectral_radius(x.A); lam = frac / rho; w = np.ones(x.n)
        approx = np.zeros(x.n); term = w.copy()
        for k in range(Kt + 1):
            approx += term; term = lam * x.A @ term
        bound = frac ** (Kt + 1) / (1 - frac) * np.linalg.norm(w)
        j, ok, _ = K.certified_argmax(approx, bound)
        exact = int(np.argmax(C.katz(x.A, lam)))
        cert.append(ok)
        (correct_if_cert if ok else agree_uncert).append(j == exact)
    out[f'K={Kt}'] = dict(certified=float(np.mean(cert)),
                          correct_when_certified=(float(np.mean(correct_if_cert)) if correct_if_cert else None),
                          agree_when_not_certified=(float(np.mean(agree_uncert)) if agree_uncert else None))
    print(Kt, out[f'K={Kt}'])
    assert not correct_if_cert or all(correct_if_cert)
dump_json(out, f'{_path.OUT}/EX05_CERTIFIED.json')
