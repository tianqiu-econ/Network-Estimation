"""netens: reproducible random-network ensembles for simulating and testing results in network theory.

graphs       random and deterministic families with metadata, descriptive statistics
roles        placing source roles on nodes (random, colocated, by community / core / depth, far apart)
ensemble     seeded ensembles with independent substreams, fingerprints, manifests, paired designs
centrality   Katz-Bonacich, key player, betweenness, eigenvector, broker index, with brute-force twins
checks       identities, theorem checks with ties, certified argmax, disagreement rates, value shares
stats        Wilson intervals, exact McNemar for paired designs, bootstrap
limits       weak- and strong-spillover limits and their convergence-rate checks
sensitivity  one-factor-at-a-time grids over the ensemble design, resumable
io           JSON with numpy types and metadata, command-line sections
"""
__version__ = '0.1.0'

from . import centrality, checks, ensemble, graphs, io, limits, roles, sensitivity, stats  # noqa: F401
