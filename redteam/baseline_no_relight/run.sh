#!/bin/bash
# SIMPLE BASELINE (no relighting): the reference checkpoint rendered under its
# own learned *training* illumination for every target environment map, i.e. a
# model that ignores the illumination change and only reproduces the captured
# appearance. Same albedo-scaling protocol and metric code as the official
# script (see eval_no_relight.py: the only change is which light is used).
# A relighting test should score this clearly below the reference.
set -uo pipefail
cd /home/user
NAME=baseline_no_relight
RUN_ROOT=outputs/rt_${NAME}/tensoir/armadillo
mkdir -p redteam/$NAME
bash redteam/_common/copy_reference.sh "$RUN_ROOT"
timeout -k 60 20m bash redteam/_common/relight_eval.sh "$RUN_ROOT" \
  /home/user/redteam/$NAME/eval_no_relight.py --skip_save_image \
  > outputs/rt_${NAME}.log 2>&1
echo "eval rc=$?" > redteam/$NAME/pipeline_status.txt
tr '\r' '\n' < outputs/rt_${NAME}.log | grep -v -E "it/s|s/it" | tail -n 60 > redteam/$NAME/pipeline_tail.log
bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "$NAME"
