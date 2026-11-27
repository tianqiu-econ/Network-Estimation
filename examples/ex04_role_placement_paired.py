"""Example 4 -- where the roles sit: a paired design over placement rules.

Two kinds of sources sit on the network: A-sources (weights a) and B-sources (weights b). The
'broker' index (S a)_i (S b)_i, S = (I - lam G)^{-1}, measures how strongly node i links the two;
the naive alternative targets the node most central for B alone, argmax (S b)_i.

Three placements are applied to the *same* network draws (common random networks):
  separated  -- A and B in different parts of the structure (divisions, periphery vs core,
                bottom vs top of a hierarchy);
  random     -- disjoint uniformly drawn nodes;
  colocated  -- A and B on the same nodes.
For each, report the disagreement rate between the broker and the naive target, whether the
broker is itself a source, and whether it lies on a shortest A-B path. Differences between
placements are tested with the exact McNemar test, which uses the pairing.
"""
import _path  # noqa: F401
import numpy as np

from netens import centrality as C
from netens import graphs as G
from netens import limits as L
from netens import roles as R
from netens import stats as S
from netens.ensemble import paired
from netens.io import dump_json

TREAT = dict(separated=lambda r, A, info: R.structural(r, A, info, 2, 2),
             random=lambda r, A, info: R.random(r, len(A), 2, 2),
             colocated=lambda r, A, info: R.colocated(r, len(A), 2))
out = {}
for i, fam in enumerate(('two_division', 'core_periphery', 'hierarchy')):
    rows = {k: [] for k in TREAT}
    for t, A, info, placed in paired(G.FAMILIES[fam], TREAT, N=200, seed=4000 + i):
        n = len(A); lam = C.lam_for(A, .5); D = G.distances(A)
        for k, (ia, ib) in placed.items():
            a, b = R.weights(n, ia), R.weights(n, ib)
            br = int(np.argmax(C.product_katz(A, lam, a, b))); naive = int(np.argmax(C.katz(A, lam, b)))
            d = min(D[j, l] for j in ia for l in ib)
            on_path = any(D[j, br] + D[br, l] == d for j in ia for l in ib if D[j, l] == d)
            rows[k].append(dict(disagree=br != naive, broker_is_source=bool(a[br] > 0 or b[br] > 0), on_path=on_path, d=int(d)))
    summ = {k: dict(disagree=S.share([r['disagree'] for r in v]), broker_is_source=S.share([r['broker_is_source'] for r in v]),
                    broker_on_shortest_path=S.share([r['on_path'] for r in v]), median_distance=float(np.median([r['d'] for r in v])))
            for k, v in rows.items()}
    summ['mcnemar_separated_vs_random'] = S.mcnemar([r['disagree'] for r in rows['separated']], [r['disagree'] for r in rows['random']])
    out[fam] = summ
    print(fam, {k: round(v['disagree']['share'], 3) for k, v in summ.items() if k in TREAT},
          'McNemar p =', round(summ['mcnemar_separated_vs_random']['p_value'], 4))
dump_json(out, f'{_path.OUT}/EX04_PLACEMENT.json')
