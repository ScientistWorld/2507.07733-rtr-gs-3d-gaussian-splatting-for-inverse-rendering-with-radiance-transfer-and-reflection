#!/bin/bash
# Run the paper's method (RTR-GS) on TensoIR armadillo and write the gym's
# output images.
#
#   bash scripts/method.sh                     # gym reference run -> outputs/RTR-GS
#   RUN_NAME=my_variant JOINT_ITERS=20000 bash scripts/method.sh
#
# Pipeline (the paper's two stages):
#   1. stage 1: hybrid rendering (radiance transfer + deferred reflection),
#      with densification, opacity reset and normal propagation
#   2. visibility baking into an occlusion volume
#   3. stage 2: joint hybrid + physically based decomposition
#   4. render <RUN_ROOT>/renders/<condition>/<view_id>.png for every pose in
#      transforms_render.json, under the recovered training light ("capture")
#      and relit with every environment map in data/downloads/envmaps
#
# Gym reference settings (defaults below) versus the paper. Every stage-1
# schedule length is the paper's value times 0.2 (STAGE1_ITERS / 30000):
#   stage 1 iterations        6000  (paper 30000)
#   diffuse transfer from     600   (paper 3000)
#   densify from / until      100 / 2000 every 100 (paper 500 / 10000 every 100)
#   opacity reset every       600   (paper 3000)
#   propagation after/until   600 / 3000 (paper 3000 / 15000)
#   position lr decay steps   6000  (paper 30000, i.e. decayed by the end of stage 1)
#   stage 2 joint iterations  10000 (paper 10000), densification off as in the
#                                    paper, whose stage 2 starts after it ended
#   visibility grid           128^3 (paper 128^3)
#   random init points        5000  (paper 100000)
#   image resolution          1/4   (200 px; paper full 800 px)
#
# Options for variants:
#   STAGE1_FROM=<run>/stage1  reuse another run's stage 1 (paired comparison of
#                             stage-2 changes); its occlusion volume is reused
#                             when it was baked at the same OCCLUSION_RES
#   RESUME=1                  keep finished stages of an interrupted run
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
STAGE1_ITERS="${STAGE1_ITERS:-6000}"
DIFFUSE_ITERATION="${DIFFUSE_ITERATION:-600}"
DENSIFY_FROM="${DENSIFY_FROM:-100}"
DENSIFY_UNTIL="${DENSIFY_UNTIL:-2000}"
OPACITY_RESET="${OPACITY_RESET:-600}"
INIT_ITER="${INIT_ITER:-600}"
PROPAGATION_UNTIL="${PROPAGATION_UNTIL:-3000}"
POSITION_LR_STEPS="${POSITION_LR_STEPS:-$STAGE1_ITERS}"
JOINT_ITERS="${JOINT_ITERS:-10000}"
STAGE2_ITERS=$((STAGE1_ITERS + JOINT_ITERS))
OCCLUSION_RES="${OCCLUSION_RES:-128}"
INIT_POINTS="${INIT_POINTS:-5000}"
RESOLUTION="${RESOLUTION:-4}"
RTR_GS_DEBUG="${RTR_GS_DEBUG:-1}"
SEED="${SEED:-0}"
STAGE1_EXTRA="${STAGE1_EXTRA:-}"
STAGE2_EXTRA="${STAGE2_EXTRA:-}"
STAGE1_FROM="${STAGE1_FROM:-}"
RESUME="${RESUME:-0}"
CONDITIONS="${CONDITIONS:-capture,bridge,city,courtyard,fireplace,forest,night,snow,sunset_120,sunset_240}"

export TORCH_HOME="${WS}/data/downloads/torch"
export RTR_GS_SYNTHETIC_INIT_POINTS="$INIT_POINTS"
export RT_SEED="$SEED"

if [ ! -f "${DATA_DIR}/transforms_render.json" ]; then
  python data/prepare_tensoir.py --output "$DATA_DIR" --envmap-output "$ENVMAP_DIR"
fi

R="${WS}/${RUN_ROOT}"
if [ "$RESUME" != "1" ]; then
  rm -rf "$R"
fi
mkdir -p "$R/scene"
# Per-run view of the visible data, so the random initial point cloud
# (points3d.ply, generated from the seeded RNG) is private to this run.
for f in "${WS}/${DATA_DIR}"/*; do
  ln -sfn "$f" "$R/scene/$(basename "$f")"
done
SCENE="$R/scene"
S1="$R/stage1"
CK1="$S1/checkpoint/chkpnt${STAGE1_ITERS}.pth"
OCC="$S1/checkpoint/occlusion_volumes.pth"
OCC_TAG="$S1/checkpoint/occlusion_res.txt"
CK2="$R/stage2/checkpoint/chkpnt${STAGE2_ITERS}.pth"

DEBUG_ARGS=()
if [ "$RTR_GS_DEBUG" = "1" ]; then
  DEBUG_ARGS+=(--debug)
fi

PY=(python)
if [ "$SEED" != "0" ]; then
  PY=(python "${WS}/method/RTR-GS/seeded_run.py")   # the vendored code hard-codes seed 0
fi

# ------------------------------------------------------------------ stage 1
if [ -n "$STAGE1_FROM" ]; then
  SRC="$(cd "$STAGE1_FROM" && pwd)"
  if [ ! -f "$CK1" ]; then
    rm -rf "$S1"
    cp -r "$SRC" "$S1"
    rm -f "$OCC" "$OCC_TAG"
    if [ -f "$SRC/checkpoint/occlusion_volumes.pth" ] && \
       [ "$(cat "$SRC/checkpoint/occlusion_res.txt" 2>/dev/null)" = "$OCCLUSION_RES" ]; then
      cp "$SRC/checkpoint/occlusion_volumes.pth" "$OCC"
      echo "$OCCLUSION_RES" > "$OCC_TAG"
    fi
    if [ -f "$(dirname "$SRC")/scene/points3d.ply" ]; then
      rm -f "$SCENE/points3d.ply"
      cp "$(dirname "$SRC")/scene/points3d.ply" "$SCENE/points3d.ply"
    fi
  fi
elif [ ! -f "$CK1" ]; then
  # shellcheck disable=SC2086
  (cd method/RTR-GS && "${PY[@]}" train.py --eval \
    -s "$SCENE" \
    -m "$S1" \
    --iterations "$STAGE1_ITERS" \
    --checkpoint_interval "$STAGE1_ITERS" \
    --save_interval "$STAGE1_ITERS" \
    --diffuse_iteration "$DIFFUSE_ITERATION" \
    --densify_from_iter "$DENSIFY_FROM" \
    --densify_until_iter "$DENSIFY_UNTIL" \
    --opacity_reset_interval "$OPACITY_RESET" \
    --init_iter "$INIT_ITER" \
    --propagation_until_iter "$PROPAGATION_UNTIL" \
    --position_lr_max_steps "$POSITION_LR_STEPS" \
    --lambda_mask_entropy 0.1 \
    --ref_map \
    --skip_eval \
    -t render_ref \
    --compute_with_prt \
    --resolution "$RESOLUTION" \
    "${DEBUG_ARGS[@]}" \
    $STAGE1_EXTRA)
fi

# ------------------------------------------------------------------ visibility baking
if [ ! -f "$OCC" ] || [ "$(cat "$OCC_TAG" 2>/dev/null)" != "$OCCLUSION_RES" ]; then
  rm -f "$OCC" "$OCC_TAG"
  (cd method/RTR-GS && python baking.py \
    --checkpoint "$CK1" \
    --bound 1.5 \
    --occlu_res "$OCCLUSION_RES")
  echo "$OCCLUSION_RES" > "$OCC_TAG"
fi

# ------------------------------------------------------------------ stage 2
if [ ! -f "$CK2" ]; then
  # shellcheck disable=SC2086
  (cd method/RTR-GS && "${PY[@]}" train.py --eval \
    -s "$SCENE" \
    -m "$R/stage2" \
    -c "$CK1" \
    --occlusion_path "$OCC" \
    --iterations "$STAGE2_ITERS" \
    --checkpoint_interval "$STAGE2_ITERS" \
    --save_interval "$STAGE2_ITERS" \
    --densify_until_iter 0 \
    --position_lr_max_steps "$POSITION_LR_STEPS" \
    --lambda_mask_entropy 0.1 \
    --lambda_reflect_strength_equal_metallic 0.1 \
    --skip_eval \
    --metallic \
    --ref_map \
    -t render_ref_pbr \
    --compute_with_prt \
    --resolution "$RESOLUTION" \
    "${DEBUG_ARGS[@]}" \
    $STAGE2_EXTRA)
fi

# ------------------------------------------------------------------ gym outputs
rm -rf "$R/renders"
(cd method/RTR-GS && python render_gym_outputs.py \
  -s "$SCENE" \
  -m "$R/stage2" \
  -c "$CK2" \
  --occlusion_path "$OCC" \
  --ref_map \
  --compute_with_prt \
  --metallic \
  -t render_ref_pbr \
  --resolution "$RESOLUTION" \
  --envmap_dir "${WS}/${ENVMAP_DIR}" \
  --render_spec "$SCENE/transforms_render.json" \
  --conditions "$CONDITIONS" \
  --out_dir "$R/renders")

echo "RTR-GS run complete: $R/renders"
