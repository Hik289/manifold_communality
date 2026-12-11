#!/usr/bin/env bash
# Controlled problems with exact charts: condition numbers, cutpoints under seven latent laws, a far threshold under
# a Pareto law, and K = 64 cutpoints under a Cauchy law. CPU only, a few minutes. Writes figures/data/*.json.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
(cd figures && $PYTHON fisher_kappa.py)
for exp in equiv tail cutpoints; do
  PYTHONPATH=src $PYTHON experiments/theory_exp.py "$exp" figures/data
done
(cd figures && $PYTHON fig_theory.py)
