#!/usr/bin/env bash
# Kolmogorov-Arnold networks: 51 regression tasks x {uniform grid, quantile grid, grid refresh, Adam on raw knots,
# Adam on log-gaps, QuantileAdam} x knot step sizes (561 runs of 2000 epochs), then the ablations of QuantileAdam.
# GPUS=0,1 spreads the runs over two GPUs (3 runs per GPU); without GPUS the runs use WORKERS CPU processes.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
WORKERS=${WORKERS:-6}
ARGS=(--workers "$WORKERS")
if [ -n "${GPUS:-}" ]; then ARGS=(--gpus "$GPUS" --per-gpu "${PER_GPU:-3}"); fi
$PYTHON experiments/run_jobs.py experiments/jobs/kan_final.txt "${ARGS[@]}"
$PYTHON experiments/run_jobs.py experiments/jobs/kan_ablation.txt "${ARGS[@]}"
$PYTHON experiments/run_jobs.py experiments/jobs/kan_ablation_init.txt "${ARGS[@]}"
