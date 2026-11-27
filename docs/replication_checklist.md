# Checklist: simulation evidence on random networks in a theory paper

## Ensembles
- [ ] Each ensemble has a name, a written definition (family, conditioning, placement, parameters, N, seed) and a table of descriptive statistics.
- [ ] Graphs, roles and parameters use independent substreams; results files store the ensemble manifest.
- [ ] Later scripts verify the manifest before reusing an ensemble.
- [ ] Spillovers normalized by the spectral radius; mean degree fixed when n varies.

## Checks
- [ ] Every closed form used in the paper is compared with a brute-force twin on every family (max relative error reported).
- [ ] Theorem checks report match share, number of mismatches, share of mismatches that are exact ties, and match share excluding ties.
- [ ] Heuristics break ties at random; expected disagreement reported.
- [ ] Approximate indices come with a certificate (gap > 2 × error bound) and the certified share.
- [ ] Limit results checked by convergence rates and by the limit prediction near the limit.

## Reporting
- [ ] Shares with Wilson intervals; other statistics with bootstrap intervals; N stated next to every number.
- [ ] Treatments compared on the same graphs with paired tests.
- [ ] One-factor-at-a-time sensitivity table for every headline rate, resumable.

## Package
- [ ] `run_all.sh` reproduces everything in order and stops at the first failure; run time stated.
- [ ] README maps every number, table and figure to the script and JSON output that produce it.
- [ ] Notation table: paper symbols ↔ variable names.
