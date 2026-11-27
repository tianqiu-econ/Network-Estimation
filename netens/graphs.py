"""Random and deterministic graph families.

Every generator takes a numpy ``Generator`` first and returns ``(A, info)``: a symmetric 0/1
adjacency matrix (float, zero diagonal) and a dict of metadata that role-placement rules can
use (community labels, core membership, depth in a hierarchy, positions...).

Random families are conditioned on connectivity by rejection when ``connected=True`` (the
default): most results on networks are stated for connected graphs, and conditioning keeps the
ensemble's definition explicit. The number of rejections is returned in ``info['tries']`` so that
the conditioning can be reported.
"""
from __future__ import annotations

from collections import deque

import numpy as np


# ----------------------------------------------------------------------------- basics
def sym(U):
    """Symmetric 0/1 matrix from the strict upper triangle of U."""
    U = np.triu(np.asarray(U, float), 1)
    return U + U.T


def is_connected(A):
    """BFS connectivity check (exact; no eigenvalue tolerance)."""
    n = len(A)
    if n == 0:
        return True
    seen = np.zeros(n, bool); seen[0] = True; q = deque([0])
    while q:
        u = q.popleft()
        for v in np.nonzero(A[u])[0]:
            if not seen[v]:
                seen[v] = True; q.append(v)
    return bool(seen.all())


def _reject(make, rng, connected, max_tries):
    for k in range(1, max_tries + 1):
        A, info = make(rng)
        if not connected or is_connected(A):
            info['tries'] = k
            return A, info
    raise RuntimeError(f'no connected draw in {max_tries} tries: make the graph denser')


# ----------------------------------------------------------------------------- random families
def erdos_renyi(rng, n, p, connected=True, max_tries=100_000):
    """G(n, p), optionally conditioned on connectivity."""
    return _reject(lambda r: (sym(r.random((n, n)) < p), {}), rng, connected, max_tries)


def erdos_renyi_mean_degree(rng, n, k, connected=True, max_tries=100_000):
    """G(n, p) with p = k / (n - 1): keeps the expected degree fixed when n varies."""
    return erdos_renyi(rng, n, k / (n - 1), connected, max_tries)


def barabasi_albert(rng, n, m):
    """Preferential attachment: start from a clique on m+1 nodes; each new node links to m distinct
    existing nodes chosen with probability proportional to degree. Always connected."""
    A = np.zeros((n, n)); A[:m + 1, :m + 1] = 1 - np.eye(m + 1)
    for v in range(m + 1, n):
        deg = A[:v, :v].sum(1)
        targets = rng.choice(v, size=m, replace=False, p=deg / deg.sum())
        A[v, targets] = A[targets, v] = 1
    return A, dict(arrival=np.arange(n), tries=1)


def watts_strogatz(rng, n, k, beta, connected=True, max_tries=100_000):
    """Ring lattice with k nearest neighbours (k even), each edge rewired with probability beta."""
    def make(r):
        A = np.zeros((n, n))
        for i in range(n):
            for s in range(1, k // 2 + 1):
                A[i, (i + s) % n] = A[(i + s) % n, i] = 1
        for i in range(n):
            for s in range(1, k // 2 + 1):
                j = (i + s) % n
                if r.random() < beta and A[i, j]:
                    cand = [u for u in range(n) if u != i and not A[i, u]]
                    if cand:
                        u = int(r.choice(cand)); A[i, j] = A[j, i] = 0; A[i, u] = A[u, i] = 1
        return A, dict(ring_position=np.arange(n))
    return _reject(make, rng, connected, max_tries)


def stochastic_block(rng, sizes, P, connected=True, max_tries=100_000):
    """Stochastic block model with block sizes ``sizes`` and link-probability matrix P."""
    sizes = list(sizes); P = np.asarray(P, float)
    lab = np.repeat(np.arange(len(sizes)), sizes)

    def make(r):
        prob = P[lab][:, lab]
        return sym(r.random(prob.shape) < prob), dict(block=lab.copy())
    return _reject(make, rng, connected, max_tries)


def two_division(rng, n, p_in=.6, cross=2, connected=True, max_tries=100_000):
    """Two dense divisions of size n/2 joined by ``cross`` random cross links (an organization with
    two departments). info['division'] in {0, 1}."""
    h = n // 2

    def make(r):
        A = np.zeros((n, n))
        for blk in (np.arange(h), np.arange(h, n)):
            sub = sym(r.random((len(blk), len(blk))) < p_in)
            A[np.ix_(blk, blk)] = sub
        for _ in range(cross):
            a, b = int(r.integers(0, h)), int(r.integers(h, n)); A[a, b] = A[b, a] = 1
        return A, dict(division=(np.arange(n) >= h).astype(int))
    return _reject(make, rng, connected, max_tries)


def core_periphery(rng, n, core=4, links=(1, 2)):
    """A clique of ``core`` nodes; every peripheral node links to between links[0] and links[1] core
    nodes. Always connected. info['core'] is a boolean mask."""
    A = np.zeros((n, n)); A[:core, :core] = 1 - np.eye(core)
    for v in range(core, n):
        k = int(rng.integers(links[0], links[1] + 1))
        for u in rng.choice(core, size=min(k, core), replace=False):
            A[u, v] = A[v, u] = 1
    return A, dict(core=np.arange(n) < core, tries=1)


def random_tree(rng, n, maxkids=3):
    """Random hierarchy: node 0 is the top; each new node reports to an earlier node with fewer than
    ``maxkids`` reports. info['depth'] is the distance to the top."""
    A = np.zeros((n, n)); kids = np.zeros(n, int); depth = np.zeros(n, int)
    for v in range(1, n):
        cand = [u for u in range(v) if kids[u] < maxkids]
        u = int(rng.choice(cand))
        A[u, v] = A[v, u] = 1; kids[u] += 1; depth[v] = depth[u] + 1
    return A, dict(depth=depth, tries=1)


def random_geometric(rng, n, radius, dim=2, connected=True, max_tries=100_000):
    """Nodes uniform in the unit cube, linked when closer than ``radius``. info['pos']."""
    def make(r):
        X = r.random((n, dim)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        return sym(D < radius), dict(pos=X)
    return _reject(make, rng, connected, max_tries)


def random_regular(rng, n, d, connected=True, max_tries=100_000):
    """d-regular simple graph by the pairing (configuration) model with rejection of loops and multi-edges."""
    if (n * d) % 2:
        raise ValueError('n * d must be even')

    def make(r):
        for _ in range(10_000):
            stubs = r.permutation(np.repeat(np.arange(n), d)).reshape(-1, 2)
            if np.any(stubs[:, 0] == stubs[:, 1]):
                continue
            A = np.zeros((n, n)); ok = True
            for a, b in stubs:
                if A[a, b]:
                    ok = False; break
                A[a, b] = A[b, a] = 1
            if ok:
                return A, {}
        raise RuntimeError('pairing model failed')
    return _reject(make, rng, connected, max_tries)


# ----------------------------------------------------------------------------- deterministic families
def star(k):
    """Hub 0 and k leaves."""
    n = k + 1; A = np.zeros((n, n)); A[0, 1:] = A[1:, 0] = 1
    return A, dict(hub=0)


def cycle(n):
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
    return A, {}


def line(n):
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    return A, {}


def complete(n):
    return 1 - np.eye(n), {}


def barbell(m, bridge=1):
    """Two cliques of size m joined by a path of ``bridge`` edges. info['side'] in {0, 1, -1 (path)}."""
    n = 2 * m + bridge - 1; A = np.zeros((n, n))
    A[:m, :m] = 1 - np.eye(m); A[n - m:, n - m:] = 1 - np.eye(m)
    path = [m - 1] + list(range(m, m + bridge - 1)) + [n - m]
    for a, b in zip(path[:-1], path[1:]):
        A[a, b] = A[b, a] = 1
    side = -np.ones(n, int); side[:m] = 0; side[n - m:] = 1
    return A, dict(side=side)


def grid2d(r, c):
    n = r * c; A = np.zeros((n, n))
    for i in range(r):
        for j in range(c):
            u = i * c + j
            if j + 1 < c:
                A[u, u + 1] = A[u + 1, u] = 1
            if i + 1 < r:
                A[u, u + c] = A[u + c, u] = 1
    return A, {}


# ----------------------------------------------------------------------------- registry
FAMILIES = {
    'erdos_renyi': lambda rng, n=12, k=3.: erdos_renyi_mean_degree(rng, n, k),
    'barabasi_albert': lambda rng, n=12, m=2: barabasi_albert(rng, n, m),
    'small_world': lambda rng, n=12, k=4, beta=.15: watts_strogatz(rng, n, k, beta),
    'two_division': lambda rng, n=12, p_in=.6, cross=2: two_division(rng, n, p_in, cross),
    'core_periphery': lambda rng, n=12, core=4: core_periphery(rng, n, core),
    'hierarchy': lambda rng, n=12, maxkids=3: random_tree(rng, n, maxkids),
    'geometric': lambda rng, n=12, radius=.45: random_geometric(rng, n, radius),
    'regular': lambda rng, n=12, d=3: random_regular(rng, n, d),
}
"""Default parametrizations with n = 12; call e.g. FAMILIES['small_world'](rng, n=20)."""


# ----------------------------------------------------------------------------- descriptive statistics
def distances(A):
    """All-pairs shortest-path lengths by BFS (-1 if unreachable)."""
    n = len(A); D = -np.ones((n, n), int); nb = [np.nonzero(A[i])[0] for i in range(n)]
    for s in range(n):
        D[s, s] = 0; q = deque([s])
        while q:
            u = q.popleft()
            for v in nb[u]:
                if D[s, v] < 0:
                    D[s, v] = D[s, u] + 1; q.append(v)
    return D


def clustering(A):
    """Global clustering coefficient (transitivity): 3 * triangles / connected triples."""
    A = np.asarray(A, float); d = A.sum(1)
    tri = np.trace(A @ A @ A) / 6; triples = np.sum(d * (d - 1) / 2)
    return float(3 * tri / triples) if triples else 0.0


def describe(A):
    """Summary statistics of a graph (for reporting what an ensemble looks like)."""
    A = np.asarray(A, float); n = len(A); d = A.sum(1); D = distances(A)
    conn = bool(np.all(D >= 0))
    return dict(n=n, edges=int(A.sum() / 2), mean_degree=float(d.mean()), max_degree=int(d.max()),
                density=float(A.sum() / (n * (n - 1))), connected=conn, diameter=int(D.max()) if conn else None,
                clustering=clustering(A), spectral_radius=float(np.max(np.abs(np.linalg.eigvalsh(A)))))
