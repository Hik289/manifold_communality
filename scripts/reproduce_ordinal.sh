#!/usr/bin/env bash
# Ordinal regression: 13 (data set, number of classes) pairs x {fixed, raw, log-gaps, QuantileAdam} x cutpoint step
# sizes (91 runs of 2000 epochs), then the class-count sweep on Kin8nm (35 runs). CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
WORKERS=${WORKERS:-6}
$PYTHON experiments/run_jobs.py experiments/jobs/ordinal_final.txt --workers "$WORKERS"
$PYTHON experiments/run_jobs.py experiments/jobs/ordinal_classes.txt --workers "$WORKERS"
