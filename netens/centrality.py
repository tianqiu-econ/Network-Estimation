"""Centralities, each with a brute-force counterpart where one exists.

Closed form                         Brute force
---------------------------------   ------------------------------------------------
Katz-Bonacich (I - lam G)^{-1} w    iterated best responses of the LQ game
key-player intercentrality          remove each node and re-solve the equilibrium
Brandes betweenness                 sum over pairs of shortest-path count ratios
product of two Katz centralities    -- (its lam -> 0 limit is in ``limits``)
"""
from __future__ import annotations

from collections import deque

import numpy as np


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvalsh(np.asarray(A, float)))))


def lam_for(A, frac):
    """Spillover lam with lam * rho(A) = frac. frac < 1 keeps (I - lam A)^{-1} = sum lam^k A^k positive."""
    return frac / spectral_radius(A)


def katz_matrix(A, lam):
    A = np.asarray(A, float)
    return np.linalg.inv(np.eye(len(A)) - lam * A)


def katz(A, lam, w=None):
    """(I - lam A)^{-1} w; w = 1 gives Bonacich centrality."""
    A = np.asarray(A, float); w = np.ones(len(A)) if w is None else np.asarray(w, float)
    return np.linalg.solve(np.eye(len(A)) - lam * A, w)


def best_response_iteration(A, lam, a, tol=1e-13, maxit=100_000):
    """Equilibrium of u_i = a_i x_i - x_i^2/2 + lam sum_j a_ij x_i x_j by iterating best responses."""
    A = np.asarray(A, float); x = np.zeros(len(A))
    for _ in range(maxit):
        x1 = a + lam * A @ x
        if np.max(np.abs(x1 - x)) < tol:
            return x1
        x = x1
    raise RuntimeError('no convergence: need lam * rho(A) < 1')


def product_katz(A, lam, a, b):
    """(S a)_i (S b)_i: how strongly node i connects the A-sources and the B-sources (a 'broker' index)."""
    S = katz_matrix(A, lam)
    return (S @ a) * (S @ b)


def eigenvector(A):
    """Perron eigenvector (positive, sums to one) of a connected graph."""
    vals, vecs = np.linalg.eigh(np.asarray(A, float))
    v = np.abs(vecs[:, int(np.argmax(vals))])
    return v / v.sum()


def degree(A):
    return np.asarray(A, float).sum(1)


def intercentrality(A, lam):
    """Key-player index b_i^2 / m_ii (Ballester, Calvo-Armengol and Zenou 2006)."""
    M = katz_matrix(A, lam); b = M.sum(1)
    return b ** 2 / np.diag(M)


def key_player_brute(A, lam, a=None):
    """Drop in aggregate equilibrium activity from removing each node, by re-solving."""
    A = np.asarray(A, float); n = len(A); a = np.ones(n) if a is None else np.asarray(a, float)
    tot = katz(A, lam, a).sum(); out = np.zeros(n)
    for i in range(n):
        k = [j for j in range(n) if j != i]
        out[i] = tot - katz(A[np.ix_(k, k)], lam, a[k]).sum()
    return out


def bfs_counts(A, s):
    """Distances from s and numbers of shortest paths from s."""
    n = len(A); dist = -np.ones(n, int); sig = np.zeros(n); dist[s] = 0; sig[s] = 1; q = deque([s])
    while q:
        u = q.popleft()
        for v in np.nonzero(A[u])[0]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1; q.append(v)
            if dist[v] == dist[u] + 1:
                sig[v] += sig[u]
    return dist, sig


def betweenness(A):
    """Brandes (2001) betweenness for an unweighted undirected graph (unnormalized)."""
    n = len(A); nb = [np.nonzero(A[i])[0] for i in range(n)]; CB = np.zeros(n)
    for s in range(n):
        order = []; pred = [[] for _ in range(n)]; sig = np.zeros(n); sig[s] = 1
        dist = -np.ones(n, int); dist[s] = 0; q = deque([s])
        while q:
            v = q.popleft(); order.append(v)
            for w in nb[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1; q.append(w)
                if dist[w] == dist[v] + 1:
                    sig[w] += sig[v]; pred[w].append(v)
        delta = np.zeros(n)
        for w in reversed(order):
            for v in pred[w]:
                delta[v] += sig[v] / sig[w] * (1 + delta[w])
            if w != s:
                CB[w] += delta[w]
    return CB / 2


def betweenness_brute(A):
    """Betweenness from the definition: sum over pairs s<t of sigma_si sigma_it / sigma_st on geodesics."""
    n = len(A); D, S = zip(*[bfs_counts(A, s) for s in range(n)]); D = np.array(D); S = np.array(S)
    out = np.zeros(n)
    for s in range(n):
        for t in range(s + 1, n):
            for i in range(n):
                if i not in (s, t) and D[s, i] + D[i, t] == D[s, t]:
                    out[i] += S[s, i] * S[i, t] / S[s, t]
    return out


def closeness(A):
    from .graphs import distances
    D = distances(A).astype(float)
    return (len(A) - 1) / D.sum(1)
