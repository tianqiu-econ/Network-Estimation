"""Placing roles on a network: which nodes are sources of A (e.g. harm, supply, infection) and which
are sources of B (e.g. evidence, demand, detection).

Results about "who should be targeted" usually depend as much on *where the roles sit* as on the
topology. Placement rules are therefore part of the ensemble definition:

* ``random``      -- roles on uniformly drawn disjoint node sets (the neutral baseline);
* ``colocated``   -- both roles on the same nodes;
* ``by_label``    -- role A in one community / part of the organization, role B in another
                     (uses graph metadata such as ``division``, ``core`` or ``block``);
* ``by_score``    -- role A at the nodes with the highest score, role B at the lowest
                     (e.g. depth in a hierarchy: harm at the bottom, monitoring at the top);
* ``far_apart``   -- role A and role B at the two ends of a longest shortest path.

Each rule returns node index arrays; ``weights`` turns them into weight vectors.
"""
from __future__ import annotations

import numpy as np

from .graphs import distances


def weights(n, nodes, total=1.0):
    """Vector of length n with ``total`` split equally over ``nodes``."""
    w = np.zeros(n); nodes = np.asarray(nodes, int)
    if len(nodes):
        w[nodes] = total / len(nodes)
    return w


def random(rng, n, ka, kb, disjoint=True):
    nodes = rng.permutation(n)
    return (nodes[:ka], nodes[ka:ka + kb]) if disjoint else (nodes[:ka], rng.permutation(n)[:kb])


def colocated(rng, n, k):
    nodes = rng.permutation(n)[:k]
    return nodes, nodes.copy()


def by_label(rng, labels, label_a, label_b, ka, kb):
    """Role A on nodes with labels == label_a, role B on labels == label_b (random within groups)."""
    labels = np.asarray(labels)
    ga = rng.permutation(np.nonzero(labels == label_a)[0]); gb = rng.permutation(np.nonzero(labels == label_b)[0])
    if len(ga) < ka or len(gb) < kb:
        raise ValueError('group too small for the requested number of role nodes')
    return ga[:ka], gb[:kb]


def by_score(rng, score, ka, kb):
    """Role A on the ka highest-score nodes, role B on the kb lowest (ties broken at random)."""
    score = np.asarray(score, float); jitter = rng.random(len(score)) * 1e-9
    order = np.argsort(-(score + jitter))
    a = order[:ka]; rest = [i for i in order[::-1] if i not in set(a)]
    return a, np.array(rest[:kb])


def far_apart(rng, A, ka=1, kb=1):
    """Role A around one end and role B around the other end of a diameter path."""
    D = distances(A); i, j = np.unravel_index(int(np.argmax(D + rng.random(D.shape) * 1e-9)), D.shape)
    a = np.argsort(D[i] + rng.random(len(D)) * 1e-9)[:ka]
    b = [v for v in np.argsort(D[j] + rng.random(len(D)) * 1e-9) if v not in set(a)][:kb]
    return a, np.array(b)


def structural(rng, A, info, ka=2, kb=2):
    """Default structural placement from metadata, falling back to ``random``:
    division 0 / 1, periphery / core, deepest / depth-1 in a hierarchy, block 0 / last block."""
    n = len(A)
    if 'division' in info:
        return by_label(rng, info['division'], 0, 1, ka, kb)
    if 'core' in info:
        return by_label(rng, info['core'], False, True, ka, kb)
    if 'depth' in info:
        d = info['depth']; a = by_score(rng, d, ka, 0)[0]
        top = [i for i in rng.permutation(np.nonzero(d == 1)[0]) if i not in set(a)]
        b = top[:kb] if len(top) >= kb else [i for i in rng.permutation(n) if i not in set(a)][:kb]
        return a, np.array(b)
    if 'block' in info:
        return by_label(rng, info['block'], 0, int(np.max(info['block'])), ka, kb)
    return random(rng, n, ka, kb)
