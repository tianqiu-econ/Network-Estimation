"""Example 1 -- define ensembles and report what they look like.

Before using an ensemble to test anything, report its basic statistics (size, density, degree,
diameter, clustering, spectral radius) and the acceptance rate of the connectivity conditioning.
Readers need this to judge whether a share computed on the ensemble is about networks they care
about.
"""
import _path  # noqa: F401
import numpy as np

from netens import graphs as G
from netens.ensemble import Ensemble
from netens.io import dump_json

out = {}
for i, (name, fam) in enumerate(G.FAMILIES.items()):
    ens = Ensemble(name, fam, N=200, seed=1000 + i)
    d = ens.describe(); out[name] = d
    print(f"{name:16s} mean degree {d['mean_degree']['mean']:.2f}  diameter {d['diameter']['mean']:.2f}  "
          f"clustering {d['clustering']['mean']:.2f}  rho {d['spectral_radius']['mean']:.2f}  "
          f"acceptance {d['acceptance_rate']:.2f}")

# the conditioning matters for sparse ER graphs: acceptance falls quickly with the mean degree
for k in (1.5, 2., 3., 4.):
    ens = Ensemble(f'er_k{k}', lambda r, k=k: G.erdos_renyi_mean_degree(r, 12, k), N=200, seed=7)
    out[f'er_mean_degree={k}'] = ens.describe()
    print(f'ER n=12, expected degree {k}: acceptance {out[f"er_mean_degree={k}"]["acceptance_rate"]:.3f}, '
          f'realized mean degree {out[f"er_mean_degree={k}"]["mean_degree"]["mean"]:.2f}')
dump_json(out, f'{_path.OUT}/EX01_GALLERY.json')
