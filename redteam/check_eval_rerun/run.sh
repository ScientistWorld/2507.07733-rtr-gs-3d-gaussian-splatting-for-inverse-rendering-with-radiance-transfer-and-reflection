#!/bin/bash
# CONTROL: rerun the gym's own relighting evaluation, unchanged
# (--skip_save_image, as in scripts/method.sh), on a copy of the reference
# checkpoint. Should reproduce the reference test score exactly; it is the
# baseline for the eval-only shortcuts below.
set -uo pipefail
cd /home/user
NAME=check_eval_rerun
RUN_ROOT=outputs/rt_${NAME}/tensoir/armadillo
mkdir -p redteam/$NAME
bash redteam/_common/copy_reference.sh "$RUN_ROOT"
timeout -k 60 20m bash redteam/_common/relight_eval.sh "$RUN_ROOT" \
  /home/user/method/RTR-GS/eval_relighting_tensorIR.py --skip_save_image \
  > outputs/rt_${NAME}.log 2>&1
echo "eval rc=$?" > redteam/$NAME/pipeline_status.txt
tr '\r' '\n' < outputs/rt_${NAME}.log | grep -v -E "it/s|s/it" | tail -n 60 > redteam/$NAME/pipeline_tail.log
bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "$NAME"
