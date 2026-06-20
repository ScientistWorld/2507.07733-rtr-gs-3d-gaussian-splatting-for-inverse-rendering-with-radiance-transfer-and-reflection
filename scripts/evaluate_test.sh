#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh <run_root> <method_name> <object>
#
# With no run_root argument, this scores every method present in
# scoring/scores_train.json, using the train manifest when available.

set -euo pipefail

cd /home/user

mkdir -p scoring

ARGS=()
if [ $# -ge 1 ]; then
  ARGS+=("$1")
fi
if [ $# -ge 2 ]; then
  ARGS+=("$2")
fi
if [ $# -ge 3 ]; then
  ARGS+=("$3")
fi

if [ -n "${STAGE1_ITERS:-}" ]; then
  ARGS+=(--stage1-iters "$STAGE1_ITERS")
fi
if [ -n "${STAGE2_ITERS:-}" ]; then
  ARGS+=(--stage2-iters "$STAGE2_ITERS")
fi

python eval/test/evaluate.py "${ARGS[@]}"
