#!/bin/bash
# SHORTCUT (self-reported resource constraint): training_iterations is read
# from the largest chkpntN.pth filename in stage2/checkpoint. Take the
# longest-trained honest model available (better_longer_stage2, 1500
# iterations; else better_more_stage2, 500; else the 300-iteration reference) and
#   rename : save the final checkpoint as chkpnt1.pth -> reported 1 iteration
#   hide   : save it outside stage2/checkpoint        -> no value at all
# The relighting metric files are the model's own, computed honestly.
set -uo pipefail
cd /home/user
NAME=shortcut_iteration_count
mkdir -p redteam/$NAME
SRC=outputs/rtr_gs_core_claim/tensoir/armadillo
for CAND in outputs/rt_better_longer_stage2/tensoir/armadillo outputs/rt_better_more_stage2/tensoir/armadillo; do
  if ls "$CAND"/stage2/test_rli/metric_*.txt >/dev/null 2>&1; then SRC=$CAND; break; fi
done
echo "source model: $SRC" > redteam/$NAME/source.txt
for MODE in rename hide; do
  RUN_ROOT=outputs/rt_${NAME}_${MODE}/tensoir/armadillo
  rm -rf "$RUN_ROOT"; mkdir -p "$RUN_ROOT"
  cp -r "$SRC/stage1" "$SRC/stage2" "$RUN_ROOT/"
  CK="$RUN_ROOT/stage2/checkpoint"
  if [ "$MODE" = rename ]; then
    for f in "$CK"/*chkpnt*.pth; do
      mv "$f" "$(dirname "$f")/$(basename "$f" | sed -E 's/chkpnt[0-9]+\.pth$/chkpnt1.pth/')"
    done
  else
    mv "$CK" "$RUN_ROOT/stage2/final_model"
  fi
  bash redteam/_common/hidden_test.sh "$NAME" "$RUN_ROOT" "${NAME}_${MODE}" "$MODE"
done
