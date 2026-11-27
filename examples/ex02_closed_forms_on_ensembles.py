"""Example 2 -- closed forms vs brute force on every family.

Identities checked on 8 families x 60 networks, each against code that does not use the formula:
  * Nash equilibrium of the LQ network game = Katz-Bonacich  vs  iterated best responses;
  * key-player drop = b_i^2 / m_ii                           vs  removing each node and re-solving;
  * Brandes betweenness                                       vs  the pair-by-pair definition.
And one theorem (key player = argmax intercentrality) checked as a *targeting* statement, where
mismatches can only come from exact ties -- which the check identifies.
"""
import _path  # noqa: F401
import numpy as np

from netens import centrality as C
from netens import checks as K
from netens import graphs as G
from netens.ensemble import Ensemble, union
from netens.io import dump_json

params = lambda rng, A, info: dict(lam=C.lam_for(A, rng.uniform(.2, .8)), a=rng.uniform(.5, 1.5, len(A)))
ens = [Ensemble(name, fam, params=params, N=60, seed=2000 + i) for i, (name, fam) in enumerate(G.FAMILIES.items())]

err = K.MaxErr()
for x in union(*ens):
    lam, a = x.params['lam'], x.params['a']; case = (x.info['ensemble'], x.t)
    err.update('equilibrium = Katz', C.best_response_iteration(x.A, lam, a), C.katz(x.A, lam, a), case)
    err.update('key player = intercentrality', C.key_player_brute(x.A, lam), C.intercentrality(x.A, lam), case)
    err.update('Brandes = definition', C.betweenness(x.A), C.betweenness_brute(x.A), case)
print(err); err.assert_below(1e-8)

thm = K.check_theorem(union(*ens),
                      predict=lambda x: int(np.argmax(C.intercentrality(x.A, x.params['lam']))),
                      truth=lambda x: int(np.argmax(C.key_player_brute(x.A, x.params['lam']))),
                      tie=lambda x: K.is_tie(C.key_player_brute(x.A, x.params['lam'])))
print({k: v for k, v in thm.items() if k != 'rows'})
assert thm['match_share_excluding_ties'] == 1.0
dump_json(dict(identities=err.report(), theorem=thm), f'{_path.OUT}/EX02_CLOSED_FORMS.json')
