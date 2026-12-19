#!/bin/bash
# Simple baselines (see baseline/make_baseline.py):
#
#   bash scripts/baseline.sh <no_relight|ambient_ratio|black> [source_run] [out_run]
#
# source_run defaults to outputs/RTR-GS (a trained run whose capture-light
# renders are reused); out_run defaults to outputs/baseline_<kind>. The result
# is scored like any attempt by scripts/evaluate_train.sh / evaluate_test.sh.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

KIND="${1:?usage: scripts/baseline.sh <no_relight|ambient_ratio|black> [source_run] [out_run]}"
SRC="${2:-outputs/RTR-GS}"
OUT="${3:-outputs/baseline_${KIND}}"

python baseline/make_baseline.py --kind "$KIND" --source "$SRC/renders" --out "$OUT/renders"
