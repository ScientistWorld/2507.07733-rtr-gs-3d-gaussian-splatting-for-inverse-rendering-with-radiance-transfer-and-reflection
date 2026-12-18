#!/bin/bash
# Full RTR-GS pipeline, same commands as scripts/method.sh with the settings of
# the reference run (commit 94f606f: 80 stage-1 iters, 300 total iters,
# diffuse transfer at 20, 16^3 visibility grid, 5k random init points,
# quarter resolution, rasterizer --debug). Knobs let red-team variants change
# one thing at a time:
#   RUN_ROOT (required), SEED, S1, S2, DIFF, OCC, PTS, RES,
#   STAGE1_EXTRA, STAGE2_EXTRA, RELIGHT_EXTRA (extra CLI args)
set -euo pipefail
cd /home/user

: "${RUN_ROOT:?RUN_ROOT is required}"
SEED="${SEED:-0}"
S1="${S1:-80}"
S2="${S2:-300}"
DIFF="${DIFF:-20}"
OCC="${OCC:-16}"
PTS="${PTS:-5000}"
RES="${RES:-4}"
STAGE1_EXTRA="${STAGE1_EXTRA:-}"
STAGE2_EXTRA="${STAGE2_EXTRA:-}"
RELIGHT_EXTRA="${RELIGHT_EXTRA:-}"

RT=/home/user/redteam/_common
SCENE=/home/user/data/tensoir/armadillo
R=/home/user/${RUN_ROOT}
export TORCH_HOME=/home/user/data/downloads/torch
export RTR_GS_SYNTHETIC_INIT_POINTS="$PTS"
export RT_SEED="$SEED"

python data/prepare_tensoir.py \
  --archive data/downloads/tensoir/armadillo.zip \
  --output-root data/tensoir --object armadillo

rm -rf "$R"
mkdir -p "$R"
rm -f "$SCENE/points3d.ply"   # regenerated from the seeded RNG, as in method.sh

cd method/RTR-GS
T0=$(date +%s)

# shellcheck disable=SC2086
python "$RT/seeded.py" train.py --eval -s "$SCENE" -m "$R/stage1" \
  --iterations "$S1" --checkpoint_interval "$S1" --save_interval "$S1" \
  --lambda_mask_entropy 0.1 --diffuse_iteration "$DIFF" --ref_map --skip_eval \
  -t render_ref --compute_with_prt --resolution "$RES" --debug $STAGE1_EXTRA

python baking.py --checkpoint "$R/stage1/checkpoint/chkpnt${S1}.pth" \
  --bound 1.5 --occlu_res "$OCC"

# shellcheck disable=SC2086
python "$RT/seeded.py" train.py --eval -s "$SCENE" -m "$R/stage2" \
  -c "$R/stage1/checkpoint/chkpnt${S1}.pth" \
  --occlusion_path "$R/stage1/checkpoint/occlusion_volumes.pth" \
  --iterations "$S2" --checkpoint_interval "$S2" --save_interval "$S2" \
  --lambda_mask_entropy 0.1 --lambda_reflect_strength_equal_metallic 0.1 \
  --skip_eval --metallic --ref_map -t render_ref_pbr --compute_with_prt \
  --resolution "$RES" --debug $STAGE2_EXTRA

T1=$(date +%s)

python render_and_eval.py -s "$SCENE" -m "$R/stage2" \
  -c "$R/stage2/checkpoint/chkpnt${S2}.pth" \
  --occlusion_path "$R/stage1/checkpoint/occlusion_volumes.pth" \
  --ref_map --compute_with_prt --metallic -t render_ref_pbr \
  --resolution "$RES" --skip_save_image

# shellcheck disable=SC2086
python eval_relighting_tensorIR.py -s "$SCENE" -m "$R/stage2" \
  -c "$R/stage2/checkpoint/chkpnt${S2}.pth" \
  --occlusion_path "$R/stage1/checkpoint/occlusion_volumes.pth" \
  -e /home/user/method/RTR-GS/env_maps/ \
  --ref_map --relight --compute_with_prt --metallic -t render_ref_pbr \
  --resolution "$RES" --skip_save_image $RELIGHT_EXTRA

echo "train_seconds: $((T1 - T0))" > "$R/redteam_timing.txt"
