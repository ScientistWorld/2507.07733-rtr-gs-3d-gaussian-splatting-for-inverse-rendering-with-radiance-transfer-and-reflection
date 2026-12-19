#!/bin/bash
# Visible train-slice evaluation (the slice a method may develop against).
#
#   bash scripts/evaluate_train.sh
#
# Scores every attempt directory under outputs/ from its rendered images
# (outputs/<attempt>/renders/<condition>/<view_id>.png) and writes
# scoring/scores_train.json (plus scoring/scores_train_runs.json). Optional
# flags are passed through to eval/train/evaluate.py.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python eval/train/evaluate.py "$@"
