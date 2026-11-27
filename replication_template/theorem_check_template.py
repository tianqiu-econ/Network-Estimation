"""Template: check a theorem on a named ensemble and save the result with the ensemble manifest.

Fill in ``predict`` (the theorem's closed-form prediction) and ``truth`` (brute force).
Output: THEOREM1.json
"""
import numpy as np

from netens import centrality as C
from netens import checks as K
from netens import graphs as G
from netens import roles as R
from netens.ensemble import Ensemble
from netens.io import dump_json


def roles(rng, A, info):
    ia, ib = R.random(rng, len(A), 2, 2)
    return dict(a=R.weights(len(A), ia), b=R.weights(len(A), ib))


def params(rng, A, info):
    return dict(lam=C.lam_for(A, .5))


ENSEMBLE_A = Ensemble('A', lambda r: G.erdos_renyi(r, 8, .35), roles=roles, params=params, N=240, seed=12345)


def predict(x):            # closed form from the paper
    return int(np.argmax(C.intercentrality(x.A, x.params['lam'])))


def truth(x):              # brute force, independent of the closed form
    return int(np.argmax(C.key_player_brute(x.A, x.params['lam'])))


def tie(x):
    return K.is_tie(C.key_player_brute(x.A, x.params['lam']))


if __name__ == '__main__':
    res = K.check_theorem(ENSEMBLE_A, predict, truth, tie=tie)
    print({k: v for k, v in res.items() if k != 'rows'})
    dump_json(dict(result=res, manifest=ENSEMBLE_A.manifest(), ensemble=ENSEMBLE_A.describe()), 'THEOREM1.json')
