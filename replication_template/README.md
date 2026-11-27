# Replication package: *<Paper title>*

All numbers, tables and figures based on simulated networks are reproduced by the scripts below. No data are used; every ensemble is drawn from a fixed seed.

## Requirements

Python 3.10 or later; numpy, scipy, matplotlib; `netens` (included in `lib/` or `pip install netens`).

## How to run

```
bash run_all.sh
```

About <T> on a laptop, most of it in `<slowest script>`.

## Ensembles

| Name | Definition | N | Seed | Used in |
|---|---|---|---|---|
| A | G(8, 0.35) conditioned on connectivity; 2 A-sources and 2 B-sources at random; lam·rho = 0.5 | 240 | 12345 | Section 3, Table 1 |
| B | Structured families (two divisions, core–periphery, hierarchy, small world), structural and random placement | 150 per cell | 67890 | Section 6 |

Descriptive statistics of every ensemble: `ensembles/ENSEMBLES.json`.

## Map from results to scripts

| Result | Script | Output |
|---|---|---|
| Proposition 1 (closed form = brute force) | `checks/closed_forms.py` | `CLOSED_FORMS.json` |
| Theorem 1 on Ensemble A (match share; ties) | `checks/theorem1.py` | `THEOREM1.json` |
| Disagreement rates in Section 3 | `rates/disagreement.py` | `DISAGREEMENT.json` |
| Table C.1 (sensitivity) | `rates/sensitivity.py` | `SENSITIVITY.json` |

## Conventions

| Paper | Code |
|---|---|
| $G$, $\lambda$ | `A`, `lam` |
| harm sources $h$, evidence sources $w$ | `roles['a']`, `roles['b']` |
