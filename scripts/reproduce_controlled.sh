#!/usr/bin/env bash
# Controlled problems with exact charts: Fisher condition numbers at equal masses, cutpoints under seven latent laws,
# a far threshold under a Pareto law and K = 64 cutpoints under a Cauchy law. CPU only, a few minutes.
# Writes results/controlled/*.json and prints the summary tables.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
$PYTHON experiments/fisher_kappa.py results/controlled/fisher_kappa.json
for exp in equiv tail cutpoints; do
  PYTHONPATH=src $PYTHON experiments/controlled.py "$exp" results/controlled
done
$PYTHON experiments/summarize.py controlled
