"""Example 3 -- how often do targeting criteria disagree, and how much does it cost?

On each family, compare the key player (the welfare-relevant target in the LQ game) with four
heuristics: Bonacich centrality, degree, betweenness and eigenvector centrality. Report
  * the disagreement rate (bootstrap 95% interval),
  * the share of the key player's value that the heuristic's choice attains (bootstrap interval).
Instances where the key player is an exact tie are excluded and counted. When a heuristic has tied
maximizers (degree is integer-valued; in a regular graph every Katz centrality is equal), it breaks
the tie uniformly at random and we record the *expected* disagreement and value share.
"""
import _path  # noqa: F401
import numpy as np

from netens import centrality as C
from netens import checks as K
from netens import graphs as G
from netens import stats as S
from netens.ensemble import Ensemble
from netens.io import dump_json

HEUR = dict(bonacich=lambda A, lam: C.katz(A, lam), degree=lambda A, lam: C.degree(A),
            betweenness=lambda A, lam: C.betweenness(A), eigenvector=lambda A, lam: C.eigenvector(A))
out = {}
for i, (name, fam) in enumerate(G.FAMILIES.items()):
    ens = Ensemble(name, fam, params=lambda r, A, info: dict(lam=C.lam_for(A, .5)), N=150, seed=3000 + i)
    flags = {h: [] for h in HEUR}; shares = {h: [] for h in HEUR}; ties = 0
    for x in ens:
        lam = x.params['lam']; v = C.key_player_brute(x.A, lam)
        if K.is_tie(v):
            ties += 1; continue
        kp = int(np.argmax(v))
        for h, f in HEUR.items():
            hv = f(x.A, lam)
            flags[h].append(K.random_tiebreak(hv, lambda j: j != kp))
            shares[h].append(K.random_tiebreak(hv, lambda j: K.value_share(v, j)))
    out[name] = dict(ties_excluded=ties, **{h: dict(disagree=S.bootstrap_ci(flags[h]), value_share=S.bootstrap_ci(shares[h]))
                                            for h in HEUR})
    print(f'{name:16s}', '  '.join(f"{h}: {out[name][h]['disagree']['stat']:.2f}" for h in HEUR), f'(key-player ties {ties})')
dump_json(out, f'{_path.OUT}/EX03_DISAGREEMENT.json')
