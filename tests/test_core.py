import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from netens import centrality as C  # noqa: E402
from netens import checks as K  # noqa: E402
from netens import graphs as G  # noqa: E402
from netens import limits as L  # noqa: E402
from netens import roles as R  # noqa: E402
from netens import stats as S  # noqa: E402
from netens.ensemble import Ensemble, paired  # noqa: E402
from netens.sensitivity import ofat_grid, run_grid  # noqa: E402


def test_families_are_valid():
    rng = np.random.default_rng(0)
    for name, fam in G.FAMILIES.items():
        for _ in range(5):
            A, info = fam(rng)
            assert np.allclose(A, A.T) and np.all(np.diag(A) == 0) and G.is_connected(A), name
    A, _ = G.random_regular(rng, 10, 3)
    assert np.all(A.sum(1) == 3)
    A, info = G.barbell(3, 2)
    assert G.describe(A)['diameter'] == 4 and set(info['side']) == {-1, 0, 1}


def test_centrality_twins():
    rng = np.random.default_rng(1)
    A, _ = G.erdos_renyi(rng, 9, .4); lam = C.lam_for(A, .6)
    assert np.allclose(C.intercentrality(A, lam), C.key_player_brute(A, lam))
    assert np.allclose(C.betweenness(A), C.betweenness_brute(A))
    a = rng.uniform(size=9)
    assert np.allclose(C.best_response_iteration(A, lam, a), C.katz(A, lam, a))
    A, _ = G.star(4)
    assert np.isclose(C.betweenness(A)[0], 6)          # C(4, 2) leaf pairs


def test_ensemble_reproducible_and_substreams():
    roles1 = lambda r, A, info: dict(a=R.weights(len(A), R.random(r, len(A), 2, 2)[0]))
    roles2 = lambda r, A, info: dict(a=R.weights(len(A), R.colocated(r, len(A), 3)[0]))
    e1 = Ensemble('x', G.FAMILIES['erdos_renyi'], roles=roles1, N=10, seed=3)
    e2 = Ensemble('x', G.FAMILIES['erdos_renyi'], roles=roles2, N=10, seed=3)
    assert e1.verify_manifest(Ensemble('x', G.FAMILIES['erdos_renyi'], roles=roles1, N=10, seed=3).manifest())
    assert [x.graph_fingerprint() for x in e1] == [x.graph_fingerprint() for x in e2]
    fps = [[A.sum() for _, A, _, _ in paired(G.FAMILIES['hierarchy'], T, 5, 9)]
           for T in ({'r': lambda r, A, i: R.random(r, len(A), 1, 1)},
                     {'r': lambda r, A, i: R.random(r, len(A), 1, 1), 's': lambda r, A, i: R.colocated(r, len(A), 1)})]
    assert fps[0] == fps[1]


def test_roles():
    rng = np.random.default_rng(2)
    A, info = G.two_division(rng, 12)
    a, b = R.structural(rng, A, info)
    assert np.all(info['division'][a] == 0) and np.all(info['division'][b] == 1)
    A, info = G.core_periphery(rng, 12)
    a, b = R.structural(rng, A, info)
    assert not info['core'][a].any() and info['core'][b].all()
    assert np.isclose(R.weights(5, [1, 3]).sum(), 1)


def test_checks_and_stats():
    i, ok, gap = K.certified_argmax([1., .5, .2], .2)
    assert i == 0 and ok and np.isclose(gap, .5)
    assert not K.certified_argmax([1., .9], .1)[1]
    assert K.random_tiebreak([2, 2, 1], lambda j: j == 0) == .5
    lo, hi = S.wilson(50, 100)
    assert lo < .5 < hi
    m = S.mcnemar([1, 1, 1, 0], [0, 0, 1, 0])
    assert m['n10'] == 2 and m['n01'] == 0
    d = K.disagreement(dict(a=[0, 1, 2], b=[0, 1, 1]))
    assert np.isclose(d['a vs b']['rate'], 1 / 3)


def test_limits():
    A, _ = G.line(5)
    a = R.weights(5, [0]); b = R.weights(5, [4])
    w = L.weak_limit_check(A, a, b)
    assert w['d'] == 4 and np.allclose(w['nu'], 1) and 1.9 < w['slope'] < 2.1   # bipartite: parity kills the lam^{d+1} term
    s = L.strong_limit_check(G.FAMILIES['erdos_renyi'](np.random.default_rng(4))[0])
    assert .8 < s['slope'] < 1.2


def test_sensitivity_resume(tmp_path):
    grid = ofat_grid(dict(x=[1, 2]))
    out = run_grid(lambda x=0, y=1: x + y, dict(x=0, y=1), grid, str(tmp_path / 'g.json'), verbose=False)
    assert out == {'base': 1, 'x=1': 2, 'x=2': 3}
    assert run_grid(lambda **k: 1 / 0, dict(x=0, y=1), grid, str(tmp_path / 'g.json'), resume=True, verbose=False) == out
