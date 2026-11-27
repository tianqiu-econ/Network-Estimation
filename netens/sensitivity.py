"""Sensitivity of ensemble statistics to the ensemble's design.

Numbers such as "the two criteria disagree on 20% of networks" depend on the ensemble. Report how
they move when each design choice moves, one factor at a time around a baseline: size n (holding
the mean degree fixed, otherwise n and density move together), density, spillover lam rho, the
number of role nodes, the graph family, the placement rule.

``run_grid`` saves after every cell and can resume, because these grids are the slowest part of a
replication package.
"""
from __future__ import annotations

import json
import time

from .io import NumpyEncoder, dump_json, load_json


def p_for_mean_degree(n, k):
    """Link probability giving expected degree k in G(n, p)."""
    return k / (n - 1)


def ofat_grid(variations):
    """[('base', {}), ('n=16', {'n': 16}), ...] from dict name -> list of values."""
    grid = [('base', {})]
    for name, vals in variations.items():
        grid += [(f'{name}={v}', {name: v}) for v in vals]
    return grid


def run_grid(cell, base, grid, out_path, resume=False, verbose=True):
    """Evaluate cell(**(base | kw)) for each grid entry; save after each; skip saved entries if resume."""
    res = load_json(out_path) if resume else {}
    res.pop('_meta', None)
    for name, kw in grid:
        if name in res:
            continue
        t0 = time.time(); res[name] = cell(**{**base, **kw})
        if verbose:
            print(f'{name}: {json.dumps(res[name], cls=NumpyEncoder)}  ({time.time() - t0:.1f}s)', flush=True)
        dump_json(res, out_path)
    return res
