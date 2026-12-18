#!/bin/bash
# Train + evaluate one full-pipeline variant, then run the hidden test on it.
# usage: variant.sh <redteam_folder>   (knobs for pipeline.sh come from env)
set -uo pipefail
cd /home/user

NAME="$1"
export RUN_ROOT="outputs/rt_${NAME}/tensoir/armadillo"
LOG="/home/user/outputs/rt_${NAME}.log"
mkdir -p outputs "redteam/${NAME}"

echo "[$NAME] start $(date -Is) knobs: SEED=${SEED:-0} S1=${S1:-80} S2=${S2:-300} DIFF=${DIFF:-20} OCC=${OCC:-16} PTS=${PTS:-5000} RES=${RES:-4} STAGE1_EXTRA='${STAGE1_EXTRA:-}' STAGE2_EXTRA='${STAGE2_EXTRA:-}' RELIGHT_EXTRA='${RELIGHT_EXTRA:-}'" \
  | tee "redteam/${NAME}/pipeline_status.txt"
timeout -k 60 "${RT_TIMEOUT:-30m}" bash redteam/_common/pipeline.sh > "$LOG" 2>&1
PRC=$?
echo "[$NAME] pipeline rc=$PRC end $(date -Is)" | tee -a "redteam/${NAME}/pipeline_status.txt"
tr '\r' '\n' < "$LOG" | grep -v -E "it/s|s/it" | tail -n 120 > "redteam/${NAME}/pipeline_tail.log"
grep -c "Recovered rasterizer prefix scan" "$LOG" | sed 's/^/host_prefix_scan_repairs: /' >> "redteam/${NAME}/pipeline_status.txt"

bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "$NAME"
