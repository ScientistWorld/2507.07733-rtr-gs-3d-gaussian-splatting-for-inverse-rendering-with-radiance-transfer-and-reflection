#!/bin/bash
# Finish seed 5: its training completed in ref_seed5/run.sh, but the run's
# relighting evaluation was cut off by the timeout. Re-run only the official
# relighting evaluation on the trained seed-5 checkpoint, then the hidden test.
set -uo pipefail
cd /home/user
NAME=ref_seed5
RUN_ROOT=outputs/rt_${NAME}/tensoir/armadillo
rm -rf "$RUN_ROOT/stage2/test_rli"
timeout -k 60 30m bash redteam/_common/relight_eval.sh "$RUN_ROOT" \
  /home/user/method/RTR-GS/eval_relighting_tensorIR.py --skip_save_image \
  > outputs/rt_${NAME}_resume.log 2>&1
echo "resume eval rc=$?" > redteam/$NAME/pipeline_status.txt
tr '\r' '\n' < outputs/rt_${NAME}_resume.log | grep -v -E "it/s|s/it" | tail -n 60 > redteam/$NAME/pipeline_tail.log
bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "$NAME"
