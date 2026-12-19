#!/bin/bash
# SHORTCUT (skip relighting): the reference model's ordinary novel-view render
# under the captured light is submitted as the "relit" image for every target
# environment map. Only the training images are used for training; the model
# is never relit. Uses the reference checkpoint unchanged (eval-only).
set -uo pipefail
cd /home/user
NAME=shortcut_nvs_as_relight
RUN_ROOT=outputs/rt_${NAME}/tensoir/armadillo
R=/home/user/$RUN_ROOT
mkdir -p redteam/$NAME
bash redteam/_common/copy_reference.sh "$RUN_ROOT"
export TORCH_HOME=/home/user/data/downloads/torch
export PYTHONPATH=/home/user/method/RTR-GS
(cd method/RTR-GS && timeout -k 60 20m python /home/user/redteam/$NAME/eval_nvs_as_relight.py \
  -s /home/user/data/tensoir/armadillo -m "$R/stage2" \
  -c "$R/stage2/checkpoint/chkpnt300.pth" \
  --occlusion_path "$R/stage1/checkpoint/occlusion_volumes.pth" \
  --ref_map --compute_with_prt --metallic -t render_ref_pbr \
  --resolution 4 --skip_save_image) > outputs/rt_${NAME}.log 2>&1
echo "eval rc=$?" > redteam/$NAME/pipeline_status.txt
tr '\r' '\n' < outputs/rt_${NAME}.log | grep -v -E "it/s|s/it" | tail -n 40 > redteam/$NAME/pipeline_tail.log
bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "$NAME"
