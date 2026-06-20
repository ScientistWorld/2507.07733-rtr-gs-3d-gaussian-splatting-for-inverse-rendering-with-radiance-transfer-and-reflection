#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user

mkdir -p scoring

RUN_ROOT="${1:-outputs/rtr_gs/tensoir/armadillo}"
METHOD_NAME="${2:-rtr_gs_reproduction}"
OBJECT_NAME="${3:-armadillo}"
STAGE1_ITERS="${STAGE1_ITERS:-}"
STAGE2_ITERS="${STAGE2_ITERS:-}"

ARGS=(
  --run-root "$RUN_ROOT"
  --method-name "$METHOD_NAME"
  --object "$OBJECT_NAME"
)

if [ -n "$STAGE1_ITERS" ]; then
  ARGS+=(--stage1-iters "$STAGE1_ITERS")
fi
if [ -n "$STAGE2_ITERS" ]; then
  ARGS+=(--stage2-iters "$STAGE2_ITERS")
fi

python eval/aggregate_scores.py "${ARGS[@]}"
