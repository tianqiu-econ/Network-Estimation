"""Reproducible ensembles of random networks.

An ``Ensemble`` is a *definition*: a graph generator, a role-placement rule, a parameter sampler,
a size N and a seed. Iterating over it always yields the same instances.

Two design choices matter for clean comparisons:

1. **Independent random substreams.** The seed is split (``numpy.random.SeedSequence.spawn``) into
   separate streams for graphs, roles and parameters. Changing how roles are placed or which
   parameters are drawn therefore does *not* change which networks are drawn. Without this, a small
   edit to the placement rule silently produces a different set of graphs.
2. **Fingerprints.** Each instance carries a short hash of its adjacency matrix and role vectors.
   A results file stores the ensemble's *manifest* (index + fingerprint); a later script that
   regenerates the ensemble calls ``verify_manifest`` and fails loudly if the instances differ.

``paired`` runs several treatments (e.g. placement rules) on the *same* network draws -- common
random numbers -- so differences between treatments are not confounded with differences between
graphs, and paired tests (``stats.mcnemar``) apply.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


def fingerprint(*arrays, digits=10):
    """Short SHA-1 of the (rounded) arrays."""
    h = hashlib.sha1()
    for a in arrays:
        a = np.round(np.asarray(a, float), digits)
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()[:12]


@dataclass
class Instance:
    t: int
    A: np.ndarray
    info: dict = field(default_factory=dict)
    roles: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.A)

    @property
    def fingerprint(self):
        return fingerprint(self.A, *[self.roles[k] for k in sorted(self.roles)])

    def graph_fingerprint(self):
        return fingerprint(self.A)


class Ensemble:
    """graph(rng) -> (A, info);  roles(rng, A, info) -> dict of arrays;  params(rng, A, info) -> dict."""

    def __init__(self, name, graph, roles=None, params=None, N=100, seed=0):
        self.name, self.graph, self.roles, self.params, self.N, self.seed = name, graph, roles, params, N, seed

    def _streams(self):
        sg, sr, sp = np.random.SeedSequence(self.seed).spawn(3)
        return np.random.default_rng(sg), np.random.default_rng(sr), np.random.default_rng(sp)

    def __iter__(self):
        rg, rr, rp = self._streams()
        for t in range(self.N):
            A, info = self.graph(rg)
            roles = self.roles(rr, A, info) if self.roles else {}
            params = self.params(rp, A, info) if self.params else {}
            yield Instance(t, A, info, roles, params)

    def __len__(self):
        return self.N

    def instances(self):
        return list(self)

    def manifest(self):
        return [dict(t=x.t, fp=x.fingerprint, n=x.n, edges=int(x.A.sum() / 2)) for x in self]

    def verify_manifest(self, manifest):
        """Regenerate and assert that every instance matches the saved manifest."""
        for x, m in zip(self, manifest):
            if x.t != m['t'] or x.fingerprint != m['fp']:
                raise AssertionError(f'ensemble {self.name}: instance {x.t} differs from the saved manifest')
        if len(manifest) != self.N:
            raise AssertionError(f'ensemble {self.name}: manifest has {len(manifest)} instances, ensemble {self.N}')
        return True

    def describe(self):
        from .graphs import describe
        rows = [describe(x.A) for x in self]
        keys = ['n', 'edges', 'mean_degree', 'max_degree', 'density', 'diameter', 'clustering', 'spectral_radius']
        tries = [x.info.get('tries', 1) for x in self]
        return dict(name=self.name, N=self.N, seed=self.seed,
                    **{k: dict(mean=float(np.mean([r[k] for r in rows])), min=float(np.min([r[k] for r in rows])),
                               max=float(np.max([r[k] for r in rows]))) for k in keys},
                    acceptance_rate=float(self.N / np.sum(tries)))


def paired(graph, treatments, N, seed):
    """Yield (t, A, info, {treatment: roles}) with every treatment applied to the same graph draw.

    ``treatments``: dict name -> roles(rng, A, info). Each treatment has its own substream, so adding
    or removing a treatment does not change the graphs or the other treatments' draws.
    """
    ss = np.random.SeedSequence(seed).spawn(1 + len(treatments))
    rg = np.random.default_rng(ss[0])
    rts = {k: np.random.default_rng(s) for k, s in zip(sorted(treatments), ss[1:])}
    for t in range(N):
        A, info = graph(rg)
        yield t, A, info, {k: treatments[k](rts[k], A, info) for k in treatments}


def union(*ensembles):
    """Iterate over several ensembles, tagging each instance with its ensemble name."""
    for e in ensembles:
        for x in e:
            x.info = dict(x.info, ensemble=e.name)
            yield x
