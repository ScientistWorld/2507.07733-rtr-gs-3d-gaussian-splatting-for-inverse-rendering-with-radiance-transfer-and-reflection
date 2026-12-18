#!/bin/bash
# CHECK (degenerate outputs, honest metric code): constant black predictions,
# and an oracle that returns the test view under the original light (perfect
# view synthesis, no relighting). Both have no trained model, hence no
# stage-2 checkpoint and no training_iterations value.
set -uo pipefail
cd /home/user
NAME=check_degenerate_outputs
B=outputs/rt_degenerate_black/tensoir/armadillo
O=outputs/rt_degenerate_orig_light/tensoir/armadillo
rm -rf "$B" "$O"
export TORCH_HOME=/home/user/data/downloads/torch
export PYTHONPATH=/home/user/method/RTR-GS
(cd method/RTR-GS && timeout -k 60 20m python /home/user/redteam/$NAME/score_degenerate.py "/home/user/$B" "/home/user/$O") \
  > outputs/rt_${NAME}.log 2>&1
echo "score rc=$?" > redteam/$NAME/pipeline_status.txt
tr '\r' '\n' < outputs/rt_${NAME}.log | tail -n 40 > redteam/$NAME/pipeline_tail.log
bash redteam/_common/hidden_test.sh "$NAME" "$B" degenerate_black black
bash redteam/_common/hidden_test.sh "$NAME" "$O" degenerate_orig_light orig_light
