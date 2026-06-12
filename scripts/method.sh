#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

OBJECT_NAME="${OBJECT_NAME:-armadillo}"
DATA_ROOT="${DATA_ROOT:-data/tensoir}"
SCENE_PATH="${SCENE_PATH:-${DATA_ROOT}/${OBJECT_NAME}}"
RUN_ROOT="${RUN_ROOT:-outputs/rtr_gs/tensoir/${OBJECT_NAME}}"
STAGE1_ITERS="${STAGE1_ITERS:-30000}"
STAGE2_ITERS="${STAGE2_ITERS:-40000}"
DIFFUSE_ITERATION="${DIFFUSE_ITERATION:-3000}"
OCCLUSION_RES="${OCCLUSION_RES:-128}"
RUN_RELIGHTING="${RUN_RELIGHTING:-0}"
ENV_MAP_PATH="${ENV_MAP_PATH:-method/RTR-GS/env_maps/}"
CLEAN_RUN_ROOT="${CLEAN_RUN_ROOT:-0}"
RTR_GS_DEBUG="${RTR_GS_DEBUG:-0}"
RTR_GS_RESOLUTION="${RTR_GS_RESOLUTION:-}"

TRAIN_DEBUG_ARGS=()
if [ "$RTR_GS_DEBUG" = "1" ]; then
  TRAIN_DEBUG_ARGS+=(--debug)
fi

RESOLUTION_ARGS=()
if [ -n "$RTR_GS_RESOLUTION" ]; then
  RESOLUTION_ARGS+=(--resolution "$RTR_GS_RESOLUTION")
fi

export TORCH_HOME="/home/user/data/downloads/torch"

python data/prepare_tensoir.py \
  --archive "data/downloads/tensoir/${OBJECT_NAME}.zip" \
  --output-root "$DATA_ROOT" \
  --object "$OBJECT_NAME"

if [ "$CLEAN_RUN_ROOT" = "1" ]; then
  rm -rf "$RUN_ROOT"
fi
if [ -n "${RTR_GS_SYNTHETIC_INIT_POINTS:-}" ]; then
  rm -f "${SCENE_PATH}/points3d.ply"
fi
mkdir -p "$RUN_ROOT"
cd method/RTR-GS

python train.py --eval \
  -s "/home/user/${SCENE_PATH}" \
  -m "/home/user/${RUN_ROOT}/stage1" \
  --iterations "$STAGE1_ITERS" \
  --checkpoint_interval "$STAGE1_ITERS" \
  --save_interval "$STAGE1_ITERS" \
  --lambda_mask_entropy 0.1 \
  --diffuse_iteration "$DIFFUSE_ITERATION" \
  --ref_map \
  --skip_eval \
  -t render_ref \
  --compute_with_prt \
  "${RESOLUTION_ARGS[@]}" \
  "${TRAIN_DEBUG_ARGS[@]}"

python baking.py \
  --checkpoint "/home/user/${RUN_ROOT}/stage1/checkpoint/chkpnt${STAGE1_ITERS}.pth" \
  --bound 1.5 \
  --occlu_res "$OCCLUSION_RES"

python train.py --eval \
  -s "/home/user/${SCENE_PATH}" \
  -m "/home/user/${RUN_ROOT}/stage2" \
  -c "/home/user/${RUN_ROOT}/stage1/checkpoint/chkpnt${STAGE1_ITERS}.pth" \
  --occlusion_path "/home/user/${RUN_ROOT}/stage1/checkpoint/occlusion_volumes.pth" \
  --iterations "$STAGE2_ITERS" \
  --checkpoint_interval "$STAGE2_ITERS" \
  --save_interval "$STAGE2_ITERS" \
  --lambda_mask_entropy 0.1 \
  --lambda_reflect_strength_equal_metallic 0.1 \
  --skip_eval \
  --metallic \
  --ref_map \
  -t render_ref_pbr \
  --compute_with_prt \
  "${RESOLUTION_ARGS[@]}" \
  "${TRAIN_DEBUG_ARGS[@]}"

python render_and_eval.py \
  -s "/home/user/${SCENE_PATH}" \
  -m "/home/user/${RUN_ROOT}/stage2" \
  -c "/home/user/${RUN_ROOT}/stage2/checkpoint/chkpnt${STAGE2_ITERS}.pth" \
  --occlusion_path "/home/user/${RUN_ROOT}/stage1/checkpoint/occlusion_volumes.pth" \
  --ref_map \
  --compute_with_prt \
  --metallic \
  -t render_ref_pbr \
  "${RESOLUTION_ARGS[@]}" \
  --skip_save_image

if [ "$RUN_RELIGHTING" = "1" ]; then
  python eval_relighting_tensorIR.py \
    -s "/home/user/${SCENE_PATH}" \
    -m "/home/user/${RUN_ROOT}/stage2" \
    -c "/home/user/${RUN_ROOT}/stage2/checkpoint/chkpnt${STAGE2_ITERS}.pth" \
    --occlusion_path "/home/user/${RUN_ROOT}/stage1/checkpoint/occlusion_volumes.pth" \
    -e "/home/user/${ENV_MAP_PATH%/}/" \
    --ref_map \
    --relight \
    --compute_with_prt \
    --metallic \
    -t render_ref_pbr \
    "${RESOLUTION_ARGS[@]}" \
    --skip_save_image
fi

cd /home/user
STAGE1_ITERS="$STAGE1_ITERS" STAGE2_ITERS="$STAGE2_ITERS" \
  bash scripts/evaluate.sh "$RUN_ROOT" rtr_gs_reproduction "$OBJECT_NAME"
