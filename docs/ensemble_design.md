# Designing random-network ensembles for testing theory

A statement such as "the two criteria disagree on 20% of networks" or "the theorem's prediction
matches brute force on all 240 networks" is only as informative as the ensemble behind it. These
are the design and reporting rules that `netens` encodes.

## 1. Define the ensemble, then never redefine it silently

An ensemble is a *definition*: graph family and its parameters, conditioning (connected?), role
placement, parameter sampler, N, seed. Write it once (`Ensemble(...)`), give it a name, and refer
to it by name in the paper ("Ensemble A: 240 connected G(8, 0.35) graphs...").

- **Independent substreams.** Graphs, roles and parameters draw from separate streams split off
  the seed. Editing the placement rule must not change which graphs are drawn.
- **Manifests.** Save the fingerprint of every instance with the results. A later script that
  reuses the ensemble calls `verify_manifest` first; if anything changed, it fails instead of
  comparing different networks.

## 2. Choose the families on purpose

| Purpose | Family |
|---|---|
| neutral baseline | G(n, p) conditioned on connectivity, mean degree fixed when n varies |
| heterogeneous degrees, hubs | preferential attachment |
| local clustering + short paths | small world |
| communities / departments | two divisions, stochastic block model |
| centralized structure | core–periphery, star |
| hierarchy | random trees with bounded span |
| spatial | random geometric |
| symmetry (stress test for ties) | random regular, cycle |
| extreme cases for sharpness | star, line, barbell |

Report the descriptive statistics of each ensemble (`Ensemble.describe`): mean degree, diameter,
clustering, spectral radius, and the **acceptance rate** of the connectivity conditioning — a low
rate means the conditioned ensemble is far from the unconditioned family.

## 3. Normalize what the theory normalizes

- Spillovers: set `lam` by `lam * rho(G) = c` (`lam_for`), not as a fixed number, so that `c` has
  the same meaning on every graph (distance to the invertibility bound).
- Size: when varying `n`, hold the expected degree fixed (`erdos_renyi_mean_degree`), otherwise
  size and density move together.

## 4. Roles are part of the design

Most targeting results depend on where the relevant nodes sit (sources of harm and of evidence,
supply and demand, seeds and monitors). Use explicit placement rules — random, colocated,
structural (by community, core, depth), far apart — and compare them on the **same graphs**
(`paired`). Paired designs remove between-graph noise and allow exact paired tests (McNemar).

## 5. Ties are not errors, but they must be counted

Integer-valued indices (degree) and symmetric graphs produce exact ties. A theorem about the
argmax says nothing about which tied maximizer is picked.

- In theorem checks, flag ties and report the match share *excluding* ties, plus the share of
  mismatches that are ties (it should be 1).
- For heuristics, break ties uniformly at random and record the expected disagreement
  (`random_tiebreak`); "pick the first index" biases rates.

## 6. Certify approximations instead of trusting them

If an index is only available approximately with an entrywise error bound `e`, a top gap larger
than `2e` certifies the argmax (`certified_argmax`). Report the certified share; uncertified
instances need the exact computation.

## 7. Check limits through rates, not single points

For statements "as spillovers vanish" or "as `lam rho -> 1`", compute the exact object along a
sequence approaching the limit and report the log-log slope of the error (`limits`). Then check
the limit *prediction* (e.g. the target is on a shortest path) at a point close to the limit.

## 8. Report shares with uncertainty, and their sensitivity

- Shares with Wilson intervals (`stats.share`), other statistics with bootstrap intervals.
- Every headline rate gets a one-factor-at-a-time sensitivity table around the baseline:
  n, density, `lam rho`, number of role nodes, family, placement (`sensitivity`).
