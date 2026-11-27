"""Example 8 -- a two-step pipeline that provably works on the same networks.

Step A computes something on an ensemble and saves it together with the ensemble's manifest
(index + fingerprint of each instance). Step B -- typically another script, run later --
rebuilds the ensemble from its definition, calls ``verify_manifest`` (which fails if anything
changed), and only then adds new results.

It also shows why the ensemble uses independent substreams: changing the *role* rule leaves the
graph fingerprints unchanged, so a revision of the placement rule does not silently change the
networks.
"""
import _path  # noqa: F401
import numpy as np

from netens import centrality as C
from netens import graphs as G
from netens import roles as R
from netens.ensemble import Ensemble
from netens.io import dump_json, load_json

OUT = f'{_path.OUT}/EX08_STEP_A.json'


def make(role_rule):
    roles = lambda r, A, info: dict(zip('ab', [R.weights(len(A), s) for s in role_rule(r, A, info)]))
    return Ensemble('two_div', G.FAMILIES['two_division'], roles=roles, N=100, seed=8000)


ensA = make(lambda r, A, info: R.structural(r, A, info))

# ---- step A
rows = [dict(t=x.t, broker=int(np.argmax(C.product_katz(x.A, C.lam_for(x.A, .5), x.roles['a'], x.roles['b']))))
        for x in ensA]
dump_json(dict(manifest=ensA.manifest(), rows=rows), OUT)

# ---- step B (later, possibly in another script)
saved = load_json(OUT)
ensB = make(lambda r, A, info: R.structural(r, A, info))
ensB.verify_manifest(saved['manifest'])
for x, row in zip(ensB, saved['rows']):
    assert int(np.argmax(C.product_katz(x.A, C.lam_for(x.A, .5), x.roles['a'], x.roles['b']))) == row['broker']
print('step B: manifest verified, results reproduced')

# ---- changing the role rule changes the instances but not the graphs
ensC = make(lambda r, A, info: R.random(r, len(A), 2, 2))
same_graphs = all(x.graph_fingerprint() == y.graph_fingerprint() for x, y in zip(ensA, ensC))
try:
    ensC.verify_manifest(saved['manifest']); caught = False
except AssertionError:
    caught = True
print('graphs unchanged after editing the role rule:', same_graphs, '| manifest check catches the change:', caught)
assert same_graphs and caught
