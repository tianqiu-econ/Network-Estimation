# Network Estimation

`netens` — **reproducible random-network ensembles for simulating and testing results in network theory.**

Theory papers on networks routinely back their propositions with simulations: "the closed form
matches brute force on 240 random networks", "the two targeting criteria disagree on 20% of
networks", "as spillovers vanish the key player lies on a shortest path". `netens` makes that
kind of evidence reproducible and honest:

- ensembles are **definitions** (family, conditioning, role placement, parameters, N, seed) with
  **independent random substreams**, **fingerprints** and **manifests**, so that every script
  provably works on the same networks;
- every closed-form centrality has a **brute-force twin** to check against;
- theorem checks **classify mismatches as exact ties**, heuristics **break ties at random**, and
  approximate indices come with a **certified argmax**;
- shares are reported with **Wilson intervals**, treatments are compared on the same graphs
  with **exact McNemar tests**, and every headline rate gets a **resumable sensitivity grid**.

中文说明见 [README_zh.md](README_zh.md).

## Modules

| Module | Contents |
|---|---|
| `graphs` | Erdős–Rényi (connected; fixed mean degree), preferential attachment, small world, stochastic block, two divisions, core–periphery, random hierarchy, random geometric, random regular; star, cycle, line, complete, barbell, grid; descriptive statistics |
| `roles` | placing two kinds of source nodes: random, colocated, by community / core / depth, far apart |
| `ensemble` | `Ensemble` (substreams, fingerprints, manifests, `describe`), `paired` designs, `union` |
| `centrality` | Katz–Bonacich, broker index `(Sa)_i (Sb)_i`, eigenvector, degree, closeness, Brandes betweenness, key-player intercentrality — and brute-force twins (best responses, node removal, pair-by-pair betweenness) |
| `checks` | max-relative-error identities, theorem checks with ties, random tie-breaking, certified argmax, disagreement rates, value shares |
| `stats` | Wilson intervals, bootstrap intervals, exact McNemar test, group summaries |
| `limits` | weak-spillover limit (`lam^d` × shortest-path counts) and strong-spillover limit (Perron vector), with convergence-rate checks |
| `sensitivity` | one-factor-at-a-time grids over the ensemble design, resumable |
| `io` | JSON output with numpy types and metadata, command-line sections |

## Examples

All run in about 15 seconds in total (`bash examples/run_all.sh`) and write JSON to `examples/output/`.

| Example | What it shows |
|---|---|
| `ex01_ensemble_gallery.py` | descriptive statistics of eight families; how connectivity conditioning bites for sparse G(n, p) |
| `ex02_closed_forms_on_ensembles.py` | Katz, key-player and betweenness formulas vs brute force on 480 networks; a targeting theorem whose only mismatches are exact ties |
| `ex03_disagreement_rates.py` | key player vs Bonacich, degree, betweenness, eigenvector by family, with intervals, value shares and random tie-breaking |
| `ex04_role_placement_paired.py` | separated / random / colocated sources on the same graphs; broker vs naive target; McNemar tests |
| `ex05_certified_argmax.py` | truncated walk expansions with a rigorous error bound: certified share by truncation order, certified targets always correct |
| `ex06_limits.py` | weak and strong spillover limits on an ensemble: convergence slopes and limit predictions |
| `ex07_sensitivity_grid.py` | a headline rate across n (mean degree fixed), density, `lam rho`, number of sources; resumable |
| `ex08_aligned_pipeline.py` | two-step pipeline with manifest verification; editing the role rule leaves the graphs unchanged |

## Quick start

```python
import numpy as np
from netens import graphs as G, roles as R, centrality as C, checks as K
from netens.ensemble import Ensemble

roles = lambda rng, A, info: dict(zip('ab', [R.weights(len(A), s) for s in R.structural(rng, A, info)]))
ens = Ensemble('two_div', G.FAMILIES['two_division'], roles=roles, N=200, seed=1)

res = K.check_theorem(ens,
    predict=lambda x: int(np.argmax(C.intercentrality(x.A, C.lam_for(x.A, .5)))),
    truth=lambda x: int(np.argmax(C.key_player_brute(x.A, C.lam_for(x.A, .5)))),
    tie=lambda x: K.is_tie(C.key_player_brute(x.A, C.lam_for(x.A, .5))))
print(res['match_share_excluding_ties'], res['mismatches_that_are_ties'])
```

## Documents

- [`docs/ensemble_design.md`](docs/ensemble_design.md) — how to design and report ensembles
- [`docs/replication_checklist.md`](docs/replication_checklist.md) — checklist for simulation evidence in a theory paper
- [`replication_template/`](replication_template/) — README and script templates for a replication package

## Requirements

Python ≥ 3.10, numpy, scipy. Tests: `pytest -q`.

## License

MIT
