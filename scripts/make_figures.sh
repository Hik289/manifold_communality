#!/usr/bin/env bash
# Figures and tables of the paper from the records in results/ (written to figures/out/).
set -euo pipefail
cd "$(dirname "$0")/../figures"
PYTHON=${PYTHON:-python}
mkdir -p out
$PYTHON fig_overview.py --png
$PYTHON fig_theory.py
[ -d ../results/ordinal ] && { $PYTHON tab_ord.py ../results/ordinal; $PYTHON fig_ord.py ../results/ordinal; }
[ -d ../results/kan ] && { $PYTHON tab_kan.py ../results/kan; $PYTHON fig_kan.py ../results/kan; $PYTHON fig_kan_knots.py ../results/kan; }
[ -d ../results/kan_ablation ] && $PYTHON tab_abl.py ../results/kan ../results/kan_ablation
echo "figures and tables written to figures/out/"
