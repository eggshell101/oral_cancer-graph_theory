Reconciliation scripts (F25 removed, N = 38). Run from this folder:
  python3 scripts/recompute.py        -> results_main.json  (V0-V4: Stage-2, representation, association)
  python3 scripts/codetect_audit.py   -> results_codetect.json (cohort-level co-detection audit)
  python3 scripts/exp1_n38.py         -> results_exp1.json
  python3 scripts/kn_check.py         (n = 8: 127 partitions, 119 nonzero, 56.79 deg)
  mkdir -p figures && python3 scripts/fig_s3.py -> figures/Exploratory_Coabundance_Network.png
Inputs: data_rel.npz (30-genus raw/rarefied relative abundances parsed from Supplementary Tables S1-S2
with scripts/parse_si.py) and t13.json (per-file totals parsed with scripts/parse_t13.py).
Counts = round(relative abundance x file total); recovered counts are integers to within 0.002 reads.
Seeds: 20261213. Requires numpy, scipy, networkx, matplotlib.
