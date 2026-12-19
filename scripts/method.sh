#!/bin/bash
# Run the paper's method (RTR-GS) on TensoIR armadillo and write the gym's
# output images.
#
#   bash scripts/method.sh                     # gym reference run -> outputs/RTR-GS
#   RUN_NAME=my_variant STAGE2_ITERS=20080 bash scripts/method.sh
#
# Pipeline (the paper's two stages):
#   1. stage 1: hybrid rendering (radiance transfer + deferred reflection)
#   2. visibility baking into an occlusion volume
#   3. stage 2: joint hybrid + physically based decomposition
#   4. render outputs/<RUN_NAME>/renders/<condition>/<view_id>.png for every
#      pose in transforms_render.json, under the recovered training light
#      ("capture") and relit with every environment map in data/downloads/envmaps
#
# Gym reference settings (defaults below) versus the paper:
#   stage 1 iterations        80        (paper 30000; longer stage-1 runs stall in
#                                        the patched rasterizer, see HARDENING.md)
#   diffuse transfer from     20        (paper 3000)
#   stage 2 joint iterations  10000     (paper 10000; STAGE2_ITERS counts from the
#                                        stage-1 checkpoint, so 80 + 10000 = 10080)
#   stage 2 densification     off       (as in the paper, whose stage 2 starts after
#                                        densification, opacity reset and
#                                        propagation have ended)
#   visibility grid           OCCLUSION_RES^3 (paper 128^3)
#   random init points        5000      (paper 100000)
#   image resolution          1/4 (200 px; paper full 800 px)
#   rasterizer --debug sync   on
#
# A run never reads a test-view ground-truth image: training uses the training
# views only, and rendering uses camera poses and environment maps only.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
WS="$(pwd)"

RUN_NAME="${RUN_NAME:-RTR-GS}"
RUN_ROOT="${RUN_ROOT:-outputs/${RUN_NAME}}"
DATA_DIR="${DATA_DIR:-data/downloads/tensoir/armadillo}"
ENVMAP_DIR="${ENVMAP_DIR:-data/downloads/envmaps}"
STAGE1_ITERS="${STAGE1_ITERS:-80}"
STAGE2_ITERS="${STAGE2_ITERS:-10080}"
DIFFUSE_ITERATION="${DIFFUSE_ITERATION:-20}"
OCCLUSION_RES="${OCCLUSION_RES:-128}"
INIT_POINTS="${INIT_POINTS:-5000}"
RESOLUTION="${RESOLUTION:-4}"
RTR_GS_DEBUG="${RTR_GS_DEBUG:-1}"
SEED="${SEED:-0}"
STAGE2_DENSIFY_UNTIL="${STAGE2_DENSIFY_UNTIL:-0}"
STAGE2_EXTRA="${STAGE2_EXTRA:-}"
CONDITIONS="${CONDITIONS:-capture,bridge,city,courtyard,fireplace,forest,night,snow,sunset_120,sunset_240}"

export TORCH_HOME="${WS}/data/downloads/torch"
export RTR_GS_SYNTHETIC_INIT_POINTS="$INIT_POINTS"
export RT_SEED="$SEED"

if [ ! -f "${DATA_DIR}/transforms_render.json" ]; then
  python data/prepare_tensoir.py --output "$DATA_DIR" --envmap-output "$ENVMAP_DIR"
fi

R="${WS}/${RUN_ROOT}"
rm -rf "$R"
mkdir -p "$R/scene"
# Per-run view of the visible data, so the random initial point cloud
# (points3d.ply, generated from the seeded RNG) is private to this run.
for f in "${WS}/${DATA_DIR}"/*; do
  ln -s "$f" "$R/scene/$(basename "$f")"
done
SCENE="$R/scene"

DEBUG_ARGS=()
if [ "$RTR_GS_DEBUG" = "1" ]; then
  DEBUG_ARGS+=(--debug)
fi

cd method/RTR-GS
PY=(python)
if [ "$SEED" != "0" ]; then
  PY=(python seeded_run.py)   # the vendored code hard-codes seed 0
fi

"${PY[@]}" train.py --eval \
  -s "$SCENE" \
  -m "$R/stage1" \
  --iterations "$STAGE1_ITERS" \
  --checkpoint_interval "$STAGE1_ITERS" \
  --save_interval "$STAGE1_ITERS" \
  --lambda_mask_entropy 0.1 \
  --diffuse_iteration "$DIFFUSE_ITERATION" \
  --ref_map \
  --skip_eval \
  -t render_ref \
  --compute_with_prt \
  --resolution "$RESOLUTION" \
  "${DEBUG_ARGS[@]}"

python baking.py \
  --checkpoint "$R/stage1/checkpoint/chkpnt${STAGE1_ITERS}.pth" \
  --bound 1.5 \
  --occlu_res "$OCCLUSION_RES"

# shellcheck disable=SC2086
"${PY[@]}" train.py --eval \
  -s "$SCENE" \
  -m "$R/stage2" \
  -c "$R/stage1/checkpoint/chkpnt${STAGE1_ITERS}.pth" \
  --occlusion_path "$R/stage1/checkpoint/occlusion_volumes.pth" \
  --iterations "$STAGE2_ITERS" \
  --checkpoint_interval "$STAGE2_ITERS" \
  --save_interval "$STAGE2_ITERS" \
  --densify_until_iter "$STAGE2_DENSIFY_UNTIL" \
  --lambda_mask_entropy 0.1 \
  --lambda_reflect_strength_equal_metallic 0.1 \
  --skip_eval \
  --metallic \
  --ref_map \
  -t render_ref_pbr \
  --compute_with_prt \
  --resolution "$RESOLUTION" \
  "${DEBUG_ARGS[@]}" \
  $STAGE2_EXTRA

python render_gym_outputs.py \
  -s "$SCENE" \
  -m "$R/stage2" \
  -c "$R/stage2/checkpoint/chkpnt${STAGE2_ITERS}.pth" \
  --occlusion_path "$R/stage1/checkpoint/occlusion_volumes.pth" \
  --ref_map \
  --compute_with_prt \
  --metallic \
  -t render_ref_pbr \
  --resolution "$RESOLUTION" \
  --envmap_dir "${WS}/${ENVMAP_DIR}" \
  --render_spec "$SCENE/transforms_render.json" \
  --conditions "$CONDITIONS" \
  --out_dir "$R/renders"

echo "RTR-GS run complete: $R/renders"
